/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "xla/backends/cpu/transforms/cpu_priority_fusion.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/cpu/model/cpu_hlo_cost_analysis.h"
#include "xla/backends/cpu/model/cpu_performance_model.h"
#include "xla/codegen/emitters/elemental_hlo_to_mlir.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/transforms/priority_fusion_base.h"
#include "xla/layout_util.h"
#include "xla/service/cpu/cpu_instruction_fusion.h"
#include "xla/service/cpu/cpu_options.h"
#include "xla/service/fusion_node_indexing_evaluation.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/instruction_fusion.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/platform/threadpool.h"

namespace xla::cpu {
namespace {

// The ops CPU can put inside a loop fusion, because the elemental IR emitter
// generates good code for them. Verbatim from CpuInstructionFusion.
bool CanBeLoopFused(const HloInstruction& hlo) {
  return hlo.IsElementwise() || hlo.opcode() == HloOpcode::kBitcast ||
         hlo.opcode() == HloOpcode::kBroadcast ||
         hlo.opcode() == HloOpcode::kConcatenate ||
         hlo.opcode() == HloOpcode::kDynamicSlice ||
         hlo.opcode() == HloOpcode::kDynamicUpdateSlice ||
         hlo.opcode() == HloOpcode::kGather ||
         hlo.opcode() == HloOpcode::kIota || hlo.opcode() == HloOpcode::kPad ||
         hlo.opcode() == HloOpcode::kReduce ||
         hlo.opcode() == HloOpcode::kReshape ||
         hlo.opcode() == HloOpcode::kReverse ||
         hlo.opcode() == HloOpcode::kSlice ||
         hlo.opcode() == HloOpcode::kTranspose;
}

// An existing loop fusion whose contents can be merged into a consumer.
//
// CpuInstructionFusion never allows this: CanBeLoopFused() is false for a
// kFusion, so a producer that is already a fusion is always refused. That is
// nearly free there and ruinous here, because the two passes visit the graph in
// opposite orders. InstructionFusion walks the post-order in REVERSE, so a
// consumer is processed before its producers and absorbs them while they are
// still plain instructions; a producer that has already become a fusion is a
// rare corner. PriorityFusion instead dequeues by benefit, so a producer very
// often becomes a fusion before its consumer is considered -- and refusing the
// merge then leaves a chain of separate kernels, each materializing a full
// intermediate.
//
// Merging is well supported: PriorityFusionBase::Fuse() calls
// MergeFusionInstruction() for a fusion producer, the same path XLA:GPU relies
// on, and code growth stays bounded by the CodeDuplicationTooHigh check.
//
// Only kLoop qualifies. A kOutput fusion (dot+add) has its own emitter path and
// would be lost by merging it into a loop; custom fusions are opaque and are
// already excluded by IsFusible().
bool IsMergeableLoopFusion(const HloInstruction& hlo) {
  return hlo.opcode() == HloOpcode::kFusion &&
         hlo.fusion_kind() == HloInstruction::FusionKind::kLoop;
}

bool IsNonComplexNonBatchedMatrixVectorDot(const HloInstruction* hlo) {
  const Shape& hlo_shape = hlo->shape();
  return !ShapeUtil::ElementIsComplex(hlo_shape) &&
         hlo->opcode() == HloOpcode::kDot &&
         hlo_shape.dimensions().size() <= 1 &&
         hlo->dot_dimension_numbers().lhs_batch_dimensions_size() == 0;
}

bool HasExactlyOneUse(const HloInstruction& hlo_instr) {
  return hlo_instr.user_count() == 1 &&
         absl::c_count(hlo_instr.users().front()->operands(), &hlo_instr) == 1;
}

// dot + add is the one output fusion CPU has. PriorityFusion has no notion of
// output fusion, so it survives as a CanFuse special case plus a ChooseKind.
bool CanBeOutputFused(const HloInstruction* producer,
                      const HloInstruction* consumer) {
  return consumer->opcode() == HloOpcode::kAdd &&
         IsNonComplexNonBatchedMatrixVectorDot(producer) &&
         HasExactlyOneUse(*producer);
}

bool CanBeOutputFusedIntoSomeOperand(const HloInstruction* consumer) {
  return consumer->opcode() == HloOpcode::kAdd &&
         (CanBeOutputFused(consumer->operand(0), consumer) ||
          CanBeOutputFused(consumer->operand(1), consumer));
}

bool IsMaxReduction(const HloInstruction* reduce) {
  if (reduce->opcode() != HloOpcode::kReduce) {
    return false;
  }
  const HloInstruction* root = reduce->to_apply()->root_instruction();
  return root->opcode() == HloOpcode::kMaximum;
}

// Matches subtract(shift_value, broadcast(reduce)) or the reversed operand
// order subtract(broadcast(reduce), shift_value), used by exponential, i.e. the
// numerically sensitive stable-softmax shift pattern.
bool IsExpShiftCoupledSubtract(const HloInstruction& subtract,
                               const HloInstruction& shift_value,
                               const HloInstruction& reduce) {
  if (subtract.opcode() != HloOpcode::kSubtract) {
    return false;
  }
  const HloInstruction* op0 = subtract.operand(0);
  const HloInstruction* op1 = subtract.operand(1);
  const bool uses_shift_value = op0 == &shift_value || op1 == &shift_value ||
                                (op0->opcode() == HloOpcode::kBroadcast &&
                                 op0->operand(0) == &shift_value) ||
                                (op1->opcode() == HloOpcode::kBroadcast &&
                                 op1->operand(0) == &shift_value);
  const bool uses_reduce_broadcast =
      (op0->opcode() == HloOpcode::kBroadcast && op0->operand(0) == &reduce) ||
      (op1->opcode() == HloOpcode::kBroadcast && op1->operand(0) == &reduce);
  if (!uses_shift_value || !uses_reduce_broadcast) {
    return false;
  }
  return absl::c_any_of(subtract.users(), [](const HloInstruction* user) {
    return user->opcode() == HloOpcode::kExp;
  });
}

const HloInstruction* FindMaxReduceForShiftValue(
    const HloInstruction& shift_value) {
  for (const HloInstruction* user : shift_value.users()) {
    if (user->opcode() == HloOpcode::kReduce &&
        user->operand(0) == &shift_value && IsMaxReduction(user)) {
      return user;
    }
  }
  return nullptr;
}

// *** CORRECTNESS, NOT PERFORMANCE ***
//
// An elementwise op that feeds both a row-max reduction and the exp-shift
// subtraction of a stable softmax must be materialized exactly once. If it is
// duplicated, FMA contraction can make the recomputed copy differ from the copy
// the max was taken over by up to one ulp, and exp() turns that into inf/nan.
//
// CpuInstructionFusion enforces this by adding such producers to its
// do-not-duplicate set. PriorityFusion duplicates producers freely by design,
// so here it has to be a hard veto in CanFuse that no cost model can outvote.
//
// Matching any elementwise producer, not just multiply, covers numerically
// coupled shapes like add(dot, bias) as well as multiply(dot, scale), while
// staying within the reduce-max / exp-shift coupled structure.
bool IsCoupledReductionShiftExpProducer(const HloInstruction* instr) {
  if (instr->opcode() == HloOpcode::kFusion || !instr->IsElementwise()) {
    return false;
  }
  const HloInstruction* reduce = FindMaxReduceForShiftValue(*instr);
  if (reduce == nullptr) {
    return false;
  }
  return absl::c_any_of(instr->users(), [&](const HloInstruction* user) {
    return IsExpShiftCoupledSubtract(*user, *instr, *reduce);
  });
}

// Should we block the fusion of the subcomputation of the passed instruction?
// Verbatim from CpuInstructionFusion.
bool BlockSubcomputationFusion(const HloInstruction* instruction,
                               const HloModuleConfig& config) {
  HloOpcode opcode = instruction->opcode();
  if (opcode == HloOpcode::kScatter) {
    return true;
  }
  // If the instruction itself can be fused then the subcomputation should be
  // blocked as the fusion emitter can't emit fusion ops inside another fusion.
  return options::UseExperimentalLoopFusion(config) &&
         emitters::IsSupportedElementalOp(opcode);
}

// Concatenation on the minor dimension leads to inefficient code with a lot of
// branches in the innermost loop. We prefer to materialize concatenated buffers
// and run concat as a separate operation, as LLVM tends to do a better job with
// pure data movement loops.
bool IsMinorDimConcatenate(const HloInstruction* hlo) {
  // For vectors it's always beneficial to fuse concatenations.
  if (hlo->shape().dimensions().size() <= 1) {
    return false;
  }
  // For small concatenated dimensions we don't lose any performance by fusing
  // the concatenation as we don't have opportunities for vectorization anyway.
  int64_t concat_dim = hlo->concatenate_dimension();
  return concat_dim == LayoutUtil::Minor(hlo->shape().layout(), 0) &&
         hlo->shape().dimensions(concat_dim) >= 128;
}

// When we fuse a concatenate we don't take the fast path of simple memcpy /
// for-loop; instead we emit a tree mapping the input to output index with a
// depth of log2(#args), which has a large overhead for many arguments.
constexpr int64_t kMaxConcatenateArguments = 8;

// Fusing too many reductions together leads to giant LLVM modules after loop
// unrolling. TODO(b/419635451): remove once IR size is controlled directly.
constexpr int64_t kMaxReductionsInFusion = 5;

// A row or column small enough that a naive elemental traversal of it is good
// enough, so fusing a matrix-vector dot beats calling out to a GEMM kernel.
constexpr int64_t kFusionThresholdBytes = 16 * 1024;

bool IsConcatenateVeto(const HloInstruction* hlo) {
  return hlo->opcode() == HloOpcode::kConcatenate &&
         (hlo->operand_count() > kMaxConcatenateArguments ||
          IsMinorDimConcatenate(hlo));
}

// The CPU flavour of the priority queue.
class CpuPriorityFusionQueue : public PriorityFusionQueueBase {
 public:
  CpuPriorityFusionQueue(
      HloComputation* computation,
      std::unique_ptr<CpuHloCostAnalysis> cost_analysis,
      CpuCostModelOptions cost_model_options, const AliasInfo* alias_info,
      bool may_duplicate,
      const absl::flat_hash_set<const HloInstruction*>* instructions_to_skip,
      tsl::thread::ThreadPool* thread_pool)
      : PriorityFusionQueueBase(computation, cost_analysis.get(), thread_pool,
                                /*logger=*/nullptr),
        cost_analysis_(std::move(cost_analysis)),
        cost_model_options_(cost_model_options),
        performance_model_(cost_model_options),
        alias_info_(alias_info),
        may_duplicate_(may_duplicate),
        instructions_to_skip_(instructions_to_skip) {}

  bool ShouldSkip(const HloInstruction* instr) const {
    return instructions_to_skip_->contains(instr);
  }

 protected:
  bool IsFusible(const HloInstruction& instr) override {
    if (!instr.IsFusible() || ShouldSkip(&instr)) {
      return false;
    }
    if (instr.opcode() == HloOpcode::kFusion) {
      // Custom fusions (oneDNN / XNNPACK) are opaque to the elemental emitter.
      return !instr.IsCustomFusion();
    }
    if (instr.opcode() == HloOpcode::kConstant) {
      return true;
    }
    // A dot is not loop-fusible as a producer, but is a legitimate consumer in
    // the small matrix-vector case that CanFuse() handles.
    return CanBeLoopFused(instr) || instr.opcode() == HloOpcode::kDot;
  }

  void InvalidateBackendCaches(HloInstruction* instruction,
                               int64_t unique_id) override {
    performance_model_.Invalidate(*instruction);
  }

  absl::StatusOr<Priority> EstimateBenefit(
      HloInstruction* producer,
      absl::Span<HloInstruction* const> consumers) override {
    ABSL_ASSIGN_OR_RETURN(
        CpuRunTimes run_times,
        performance_model_.EstimateRunTimes(producer, cost_analysis(),
                                            consumers));
    return run_times.time_unfused - run_times.time_fused;
  }

  // Every veto CpuInstructionFusion::ShouldFuse() applies, restated for a
  // (producer, consumer) pair rather than a (consumer, operand_index) pair.
  FusionDecision CanFuse(HloInstruction* producer,
                         HloInstruction* consumer) override {
    // Don't fuse across a root instruction. A root is not always last in the
    // computation, and instructions after it are not necessarily dead -- they
    // can feed side-effecting ops like outfeed.
    if (producer == producer->parent()->root_instruction()) {
      return FusionDecision::Forbid(
          "not fusing into the output of the root instruction");
    }

    if (ShouldSkip(producer) || ShouldSkip(consumer)) {
      return FusionDecision::Forbid(
          "Don't fuse instructions from custom fusions/calls");
    }

    // *** HARD VETO, CORRECTNESS. See IsCoupledReductionShiftExpProducer. ***
    // No cost model may overrule this one: duplicating such a producer can
    // turn a stable softmax into inf/nan.
    if (IsCoupledReductionShiftExpProducer(producer)) {
      return FusionDecision::Forbid(
          "producer feeds both a max-reduce and its exp-shift subtract, so it "
          "must be materialized exactly once");
    }

    // With multi-output fusion enabled, CpuMultiOutputFusion runs after this
    // pass and wants an un-duplicated graph (see Q6 in the project plan).
    if (!may_duplicate_ && producer->user_count() > 1) {
      return FusionDecision::Forbid(
          "duplication is disabled while multi-output fusion is enabled");
    }

    if (HloPredicateIsOp<HloOpcode::kConstant>(producer) &&
        !ShapeUtil::IsEffectiveScalar(producer->shape())) {
      return FusionDecision::Forbid("Don't fuse non-scalar constants.");
    }

    // Output fusion: dot + add. Checked before the loop-fusibility test,
    // because a dot is not loop-fusible.
    if (CanBeOutputFused(producer, consumer)) {
      return FusionDecision::Allow();
    }
    if (CanBeOutputFusedIntoSomeOperand(producer)) {
      return FusionDecision::Forbid(
          "Bailing because producer can be output-fused into some operand.");
    }

    if (!CanBeLoopFused(*producer) && !IsMergeableLoopFusion(*producer)) {
      return FusionDecision::Forbid("Producer is not loop-fusible.");
    }

    if (IsConcatenateVeto(producer) || IsConcatenateVeto(consumer)) {
      return FusionDecision::Forbid("Concatenate fusion is inefficient.");
    }

    // An expensive producer fused into a consumer that re-reads its elements is
    // recomputed once per read. The cost model does account for duplication
    // across consumers, but not for re-reads inside one consumer, so this stays
    // a veto.
    const int64_t operand_index = consumer->operand_index(producer);
    if (producer->opcode() != HloOpcode::kFusion &&
        CpuInstructionFusion::IsExpensive(*producer) &&
        consumer->ReusesOperandElements(operand_index)) {
      return FusionDecision::Forbid("Fusion is not profitable.");
    }

    // Fusing too many reductions together leads to giant LLVM modules after
    // loop unrolling, and X86TargetLowering::PerformDAGCombine can then spend
    // tens of minutes trying to combine loads.
    if (consumer->opcode() == HloOpcode::kFusion &&
        producer->opcode() == HloOpcode::kReduce) {
      int64_t num_fused_reductions = absl::c_count_if(
          consumer->fused_instructions(), [](const HloInstruction* instr) {
            return instr->opcode() == HloOpcode::kReduce;
          });
      if (num_fused_reductions > kMaxReductionsInFusion) {
        return FusionDecision::Forbid(
            "Too many reductions inside single fusion.");
      }
    }

    // Non-loop fusion producers were already refused by the loop-fusibility
    // check above; see IsMergeableLoopFusion().

    // Don't fuse if it would cause too much code duplication, because of
    // inefficiencies in the fusion emitter.
    // TODO(b/119692968): Remove once the emitter handles arbitrary fusions.
    if (may_duplicate_ && consumer->opcode() == HloOpcode::kFusion) {
      FusionNodeIndexingEvaluation evaluation(consumer);
      if (evaluation.CodeDuplicationTooHigh(producer)) {
        return FusionDecision::Forbid("Code duplication too high");
      }
      // A tunable limit on top of the built-in one. This is the only lever
      // that acts directly on duplication: the roofline hides duplicated
      // compute whenever the fused consumer is memory bound, so
      // max(compute, memory) cannot express it, and P5-b measured that the
      // benchmarks which gained instructions through duplication are exactly
      // the ones that lost time. Broadcasts are exempt for the same reason the
      // built-in check exempts them -- materializing a broadcast is worse.
      if (producer->opcode() != HloOpcode::kBroadcast &&
          evaluation.EvaluateEmittedInstructions(producer) >
              cost_model_options_.max_code_duplication) {
        return FusionDecision::Forbid(
            "Code duplication above the tuned CPU limit");
      }
    }

    if (auto in_place = InstructionFusion::ShouldFuseInPlaceOp(
            producer, consumer, alias_info_, std::nullopt);
        !in_place) {
      return in_place;
    }

    if (consumer->opcode() == HloOpcode::kDot) {
      // In the general case we call out to an optimized "black box" GEMM for a
      // dot, which precludes fusion. The exception is a matrix*vector or
      // vector*matrix dot where fusion gets rid of the larger tensor and the
      // remaining row/column is small enough to fit in L1, so that a naive
      // elemental traversal is good enough.
      const Shape& output_shape = consumer->shape();
      if (output_shape.dimensions().size() <= 1) {
        if (consumer->operand(0)->shape().dimensions().size() == 1 &&
            operand_index == 1 &&
            ShapeUtil::ByteSizeOfElements(consumer->operand(0)->shape()) <
                kFusionThresholdBytes) {
          return FusionDecision::Allow();
        }
        if (consumer->operand(1)->shape().dimensions().size() == 1 &&
            operand_index == 0 &&
            ShapeUtil::ByteSizeOfElements(consumer->operand(1)->shape()) <
                kFusionThresholdBytes) {
          return FusionDecision::Allow();
        }
      }
      return FusionDecision::Forbid(
          "Not fusing: dot consumer is not a small matrix-vector product.");
    }

    if (consumer->IsLoopFusion()) {
      return FusionDecision::Allow();
    }
    if (CanBeLoopFused(*consumer)) {
      return FusionDecision::Allow();
    }
    return FusionDecision::Forbid("Not fusing: not found a fusible case");
  }

 private:
  std::unique_ptr<CpuHloCostAnalysis> cost_analysis_;
  CpuCostModelOptions cost_model_options_;
  CpuPerformanceModel performance_model_;
  const AliasInfo* alias_info_;
  bool may_duplicate_;
  const absl::flat_hash_set<const HloInstruction*>* instructions_to_skip_;
};

}  // namespace

void CpuPriorityFusion::ComputeInstructionsToSkip(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  instructions_to_skip_.clear();
  for (auto* computation : module->MakeComputationPostOrder(execution_threads)) {
    for (auto* instruction : computation->MakeInstructionPostOrder()) {
      if (instruction->IsCustomFusion()) {
        instructions_to_skip_.insert(instruction);
      } else if (instruction->opcode() == HloOpcode::kCustomCall) {
        auto* callable = Cast<HloCallableInstruction>(instruction);
        if (callable->called_computations().empty()) {
          continue;
        }
        for (const HloInstruction* instr :
             callable->called_computation()->instructions()) {
          instructions_to_skip_.insert(instr);
        }
      } else if (BlockSubcomputationFusion(instruction, module->config())) {
        for (const auto* called : instruction->called_computations()) {
          for (const auto* instr : called->instructions()) {
            instructions_to_skip_.insert(instr);
          }
        }
      }
    }
  }
}

absl::StatusOr<std::unique_ptr<PriorityFusionQueueBase>>
CpuPriorityFusion::CreateQueue(HloComputation* computation) {
  HloCostAnalysis::Options cost_analysis_options;
  // count_multiple_input_accesses stays false: on CPU a re-read of a buffer we
  // just touched is a cache hit, and CpuPerformanceModel's bandwidth step
  // function already prices small working sets as fast.
  auto cost_analysis =
      std::make_unique<CpuHloCostAnalysis>(cost_analysis_options);
  auto queue = std::make_unique<CpuPriorityFusionQueue>(
      computation, std::move(cost_analysis), cost_model_options_, alias_info_,
      may_duplicate_, &instructions_to_skip_, thread_pool_);
  ABSL_RETURN_IF_ERROR(queue->Initialize());
  return queue;
}

HloInstruction::FusionKind CpuPriorityFusion::ChooseKind(
    const HloInstruction* producer, const HloInstruction* consumer) {
  return CanBeOutputFused(producer, consumer)
             ? HloInstruction::FusionKind::kOutput
             : HloInstruction::FusionKind::kLoop;
}

FusionDecision CpuPriorityFusion::CanFuseConstant(
    const HloInstruction* constant, const HloInstruction* user) {
  if (instructions_to_skip_.contains(user)) {
    return FusionDecision::Forbid(
        "Don't fuse instructions from custom fusions/calls");
  }
  if (!ShapeUtil::IsEffectiveScalar(constant->shape())) {
    return FusionDecision::Forbid("Don't fuse non-scalar constants.");
  }
  // Fuse constants in general, but avoid creating two-instruction fusions with
  // just a constant and one other node -- same rule as CpuInstructionFusion.
  if (user->opcode() != HloOpcode::kFusion) {
    return FusionDecision::Forbid(
        "Not fusing: insufficient non-constant nodes.");
  }
  if (user->IsCustomFusion()) {
    return FusionDecision::Forbid("Not fusing into a custom fusion.");
  }
  return FusionDecision::Allow();
}

absl::StatusOr<bool> CpuPriorityFusion::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  cost_model_options_ = CpuCostModelOptions::FromModuleConfig(module->config());
  // A malformed or misspelled xla_backend_extra_options key is silently
  // ignored, which makes a whole benchmark sweep look like it ran when it did
  // not. Log what actually took effect so that is checkable.
  VLOG(1) << "CpuPriorityFusion running with " << cost_model_options_.ToString();
  ComputeInstructionsToSkip(module, execution_threads);
  return PriorityFusionBase::RunImpl(module, execution_threads);
}

}  // namespace xla::cpu
