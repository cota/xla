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

#include "xla/hlo/transforms/priority_fusion_base.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/blocking_counter.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "llvm/ADT/STLExtras.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/analysis/hlo_dfs_reachability.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instruction_utils.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/service/hlo_graph_dumper.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/logging.h"

namespace xla {

PriorityFusionQueueBase::PriorityFusionQueueBase(
    HloComputation* computation, HloCostAnalysis* cost_analysis,
    tsl::thread::ThreadPool* thread_pool, PriorityFusionLogger* logger)
    : computation_(computation),
      cost_analysis_(cost_analysis),
      thread_pool_(thread_pool),
      logger_(logger),
      reachability_(HloDfsReachability::Build(computation)),
      dump_fusion_visualization_(computation->parent()
                                     ->config()
                                     .debug_options()
                                     .xla_dump_fusion_visualization()) {}

absl::Status PriorityFusionQueueBase::Initialize() {
  VLOG(2) << "Running full HLO cost analysis for " << computation_->name();
  ABSL_RETURN_IF_ERROR(computation_->Accept(cost_analysis_));

  std::vector<HloInstruction*> instructions;
  for (auto* instruction : computation_->MakeInstructionPostOrder()) {
    ABSL_RETURN_IF_ERROR(PrimeCostModel(instruction));
    if (HloPredicateIsOp<HloOpcode::kParameter>(instruction) ||
        instruction->user_count() == 0 || !instruction->IsFusible() ||
        HloPredicateIsOp<HloOpcode::kTuple, HloOpcode::kGetTupleElement>(
            instruction)) {
      continue;
    }
    instructions.push_back(instruction);
  }

  return ComputeAndSetPriorities(instructions);
}

absl::Status PriorityFusionQueueBase::ComputeAndSetPriorities(
    const std::vector<HloInstruction*>& instructions) {
  ABSL_ASSIGN_OR_RETURN(std::vector<Priority> priorities,
                        ComputePriorities(instructions));

  for (auto [instruction, priority] : llvm::zip(instructions, priorities)) {
    auto key = std::make_pair(priority, instruction->unique_id());

    // Remove the instruction's stale entry, if any.
    auto reverse_it = reverse_map_.find(instruction);
    if (reverse_it != reverse_map_.end()) {
      const PriorityQueue::iterator& queue_it = reverse_it->second;
      // Priority didn't change. Nothing to do.
      if (key == queue_it->first) {
        continue;
      }
      producer_priority_queue_.erase(queue_it);
      reverse_map_.erase(reverse_it);
    }

    // A negative priority means fusing this producer is a pessimisation.
    if (priority < absl::ZeroDuration()) {
      if (dump_fusion_visualization_ && priority != -absl::InfiniteDuration()) {
        RegisterFusionState(
            *computation_,
            absl::StrCat("Rejected |", instruction->name(),
                         "|: Negative benefit (",
                         absl::FormatDuration(priority), ")"),
            *instruction);
      }
      continue;
    }

    auto emplace_result = producer_priority_queue_.emplace(key, instruction);
    reverse_map_.emplace(instruction, emplace_result.first);
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<PriorityFusionQueueBase::Priority>>
PriorityFusionQueueBase::ComputePriorities(
    const std::vector<HloInstruction*>& instructions) {
  auto schedule_or_run = [this](std::function<void()> fn) {
    if (thread_pool_) {
      thread_pool_->Schedule(std::move(fn));
    } else {
      fn();
    }
  };
  absl::BlockingCounter counter(instructions.size());
  std::vector<absl::StatusOr<Priority>> priorities_or_status(
      instructions.size());

  for (size_t i = 0; i < instructions.size(); ++i) {
    schedule_or_run([&, i] {
      priorities_or_status[i] = CalculateProducerPriority(instructions[i]);
      counter.DecrementCount();
    });
  }
  counter.Wait();

  std::vector<Priority> priorities(instructions.size());
  for (size_t i = 0; i < instructions.size(); ++i) {
    ABSL_ASSIGN_OR_RETURN(priorities[i], priorities_or_status[i]);
  }
  return priorities;
}

bool PriorityFusionQueueBase::DequeueNextProducer() {
  current_producer_ = nullptr;
  current_consumers_.clear();

  while (!producer_priority_queue_.empty() && current_consumers_.empty()) {
    auto next_it = std::prev(producer_priority_queue_.end());

    current_producer_ = next_it->second;
    producer_priority_queue_.erase(next_it);
    reverse_map_.erase(current_producer_);

    current_consumers_ = current_producer_->users();
    auto preferred_consumer = GetPreferredConsumer(current_producer_);
    if (preferred_consumer) {
      current_consumers_ = {*preferred_consumer};
    }

    if (IsFusibleBitcast(*current_producer_)) {
      // Bitcasts are not required to be fusible into all of their users
      // (CalculateProducerPriority skips that check for them), so filter here.
      llvm::erase_if(current_consumers_, [&](HloInstruction* consumer) {
        return !CanFuseCached(current_producer_, consumer);
      });
    }
  }

  if (current_consumers_.empty()) {
    return false;
  }
  OnProducerDequeued();
  return true;
}

absl::Status PriorityFusionQueueBase::UpdatePriorities() {
  // Refresh the cost analysis for every dirty instruction before recomputing
  // any priority: a priority derived from a stale cost analysis is silently
  // wrong, so the ordering is an invariant of this class, not of the backend.
  for (auto* instruction : to_update_priority_) {
    ABSL_RETURN_IF_ERROR(cost_analysis_->RevisitInstruction(instruction));
  }
  for (auto* instruction : to_update_priority_) {
    ABSL_RETURN_IF_ERROR(PrimeCostModel(instruction));
  }

  ABSL_RETURN_IF_ERROR(ComputeAndSetPriorities(std::vector<HloInstruction*>{
      to_update_priority_.begin(), to_update_priority_.end()}));

  to_update_priority_.clear();
  operands_to_new_consumers_.clear();
  return absl::OkStatus();
}

void PriorityFusionQueueBase::PreFusion(HloInstruction* producer,
                                        HloInstruction* consumer) {
  if (dump_fusion_visualization_) {
    RegisterFusionState(
        *computation_,
        absl::StrCat("About to fuse |", producer->name(), "| into |",
                     consumer->name(), "| inside PriorityFusion"),
        *consumer, producer);
  }
}

void PriorityFusionQueueBase::InvalidateCaches(HloInstruction* instruction,
                                              int64_t unique_id) {
  {
    absl::MutexLock lock(can_fuse_cache_mutex_);
    can_fuse_cache_.erase(instruction);
    for (const HloInstruction* operand : instruction->operands()) {
      auto it = can_fuse_cache_.find(operand);
      if (it != can_fuse_cache_.end()) {
        it->second.erase(instruction);
      }
    }
  }
  InvalidateBackendCaches(instruction, unique_id);
}

void PriorityFusionQueueBase::OnFusingInstruction(
    HloInstruction* fusion, HloInstruction* original_producer,
    HloInstruction* original_consumer, int64_t original_consumer_operand_index,
    int64_t original_consumer_unique_id, bool use_multi_output_fusion) {
  if (logger_) {
    logger_->LogFusion(*fusion, *original_producer, *original_consumer);
  }
  if (dump_fusion_visualization_) {
    RegisterFusionState(
        *computation_,
        absl::StrCat("Fused |", original_producer->name(), "| into |",
                     fusion->name(), "| inside PriorityFusion"),
        *fusion);
  }

  if (fusion != original_consumer) {
    // The original consumer was replaced by the fusion, but its pointer can
    // still be referenced, e.g. from to_update_priority_ (priorities are
    // recomputed before DCE runs). Drop every reference to it here.
    reachability_->OnInstructionReplaced(/*previous=*/original_consumer,
                                         /*now=*/fusion);
    RemoveInstruction(original_consumer);
  }
  if (use_multi_output_fusion) {
    // A multi-output fusion rewires the graph enough that the incremental
    // update above is not enough; rebuild reachability from scratch.
    reachability_ = HloDfsReachability::Build(computation_);
  }

  // Collect the instructions whose priorities need to be updated.
  for (HloInstruction* operand : fusion->operands()) {
    if (operand == original_producer ||
        HloPredicateIsOp<HloOpcode::kConstant, HloOpcode::kGetTupleElement>(
            operand)) {
      continue;
    }
    // Only fusible instructions matter; e.g. an rng with more than one user is
    // not fusible.
    if (!operand->IsFusible()) {
      continue;
    }

    to_update_priority_.insert(operand);
    // Record the consumer this operand just gained, so that a backend can
    // update the operand's priority incrementally.
    operands_to_new_consumers_[operand].push_back(fusion);
  }
  to_update_priority_.insert(fusion);
}

void PriorityFusionQueueBase::RemoveInstruction(HloInstruction* instruction) {
  to_update_priority_.erase(instruction);

  auto reverse_it = reverse_map_.find(instruction);
  if (reverse_it == reverse_map_.end()) {
    return;
  }
  producer_priority_queue_.erase(reverse_it->second);
  reverse_map_.erase(reverse_it);
}

bool PriorityFusionQueueBase::IsFusibleBitcast(const HloInstruction& instr) {
  return instr.opcode() == HloOpcode::kBitcast &&
         hlo_instruction_utils::KeepsBitwidth(instr);
}

absl::StatusOr<PriorityFusionQueueBase::Priority>
PriorityFusionQueueBase::CalculateProducerPriority(HloInstruction* producer) {
  // Bitcasts are no-ops, so they should always be fused first.
  if (IsFusibleBitcast(*producer)) {
    return absl::InfiniteDuration();
  }
  // We always fuse constants, but the cost model doesn't handle them well:
  // fusing a constant changes costs significantly, and recomputing priorities
  // around them is pointless. So they are all fused at the very end instead.
  if (HloPredicateIsOp<HloOpcode::kConstant>(producer)) {
    return -absl::InfiniteDuration();
  }

  if (auto fusion_decision = CanFuseWithAllNonBitcastUsers(producer);
      !fusion_decision) {
    LogProducerIneligible(producer, fusion_decision);
    return -absl::InfiniteDuration();
  }

  return EstimateBenefit(producer, producer->users());
}

FusionDecision PriorityFusionQueueBase::CanFuseCached(
    HloInstruction* producer, HloInstruction* consumer) {
  {
    absl::MutexLock lock(can_fuse_cache_mutex_);
    auto& producer_cache = can_fuse_cache_[producer];

    auto it = producer_cache.find(consumer);
    if (it != producer_cache.end()) {
      return it->second;
    }
  }
  auto fusion_decision = CanFuse(producer, consumer);

  // The lock is required because writing to a flat_hash_map is not thread-safe
  // even for different keys. This is never called concurrently for the same
  // producer, so no value can be overwritten.
  {
    absl::MutexLock lock(can_fuse_cache_mutex_);
    can_fuse_cache_[producer].insert_or_assign(consumer, fusion_decision);
  }

  return fusion_decision;
}

FusionDecision PriorityFusionQueueBase::CanFuseWithAllNonBitcastUsers(
    HloInstruction* producer) {
  if (producer->users().empty()) {
    return FusionDecision::Forbid("No users to fuse");
  }

  bool has_non_bitcast_user = false;
  for (const auto& user : producer->users()) {
    if (IsFusibleBitcast(*user)) {
      continue;
    }
    has_non_bitcast_user = true;
    if (auto fusion_decision = CanFuseCached(producer, user);
        !fusion_decision) {
      VLOG(10) << "Cannot fuse " << producer->name() << " with " << user->name()
               << ", because: " << fusion_decision.Explain();
      if (dump_fusion_visualization_) {
        RegisterFusionState(
            *computation_,
            absl::StrCat("Cannot fuse producer |", producer->name(),
                         "| with consumer |", user->name(),
                         "|: ", fusion_decision.Explain()),
            *user, producer);
      }
      return fusion_decision;
    }
  }
  if (!has_non_bitcast_user) {
    return FusionDecision::Forbid(
        "not fusing because there are only bitcast users");
  }
  return FusionDecision::Allow();
}

bool PriorityFusionQueueBase::OperandReachableFromProducer(
    const HloInstruction* producer, const HloInstruction* consumer) {
  for (const auto* consumer_operand : consumer->operands()) {
    CHECK(reachability_->IsPresent(consumer_operand) &&
          reachability_->IsPresent(producer))
        << "Reachability map is incomplete. This should never happen.";
    if (producer != consumer_operand &&
        reachability_->IsReachable(producer, consumer_operand)) {
      return true;
    }
  }
  return false;
}

std::optional<PriorityFusionQueueBase::Priority>
PriorityFusionQueueBase::GetCurrentPriority(HloInstruction* producer) const {
  auto it = reverse_map_.find(producer);
  if (it == reverse_map_.end()) {
    return std::nullopt;
  }
  return it->second->first.first;
}

absl::Span<HloInstruction* const> PriorityFusionQueueBase::NewConsumersOf(
    HloInstruction* operand) {
  auto it = operands_to_new_consumers_.find(operand);
  if (it == operands_to_new_consumers_.end()) {
    return {};
  }
  return it->second;
}

std::vector<HloInstruction*> PriorityFusionQueueBase::OperandsWithNewConsumers()
    const {
  std::vector<HloInstruction*> result;
  result.reserve(operands_to_new_consumers_.size());
  for (const auto& [operand, consumers] : operands_to_new_consumers_) {
    result.push_back(operand);
  }
  return result;
}

void PriorityFusionQueueBase::LogProducerIneligible(
    HloInstruction* producer, const FusionDecision& decision) {
  if (logger_) {
    logger_->LogProducerIneligible(*producer, decision.Explain());
  }
  if (dump_fusion_visualization_) {
    RegisterFusionState(*computation_,
                        absl::StrCat("Ineligible |", producer->name(),
                                     "|: ", decision.Explain()),
                        *producer);
  }
}

bool IsSmallConstant(const HloInstruction* instr) {
  return HloPredicateIsOp<HloOpcode::kConstant>(instr) &&
         instr->shape().IsArray() && ShapeUtil::ElementsIn(instr->shape()) <= 1;
}

std::vector<HloComputation*> PriorityFusionBase::GetFusibleComputations(
    const HloModule& module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  auto result = module.MakeComputationPostOrder(execution_threads);
  absl::flat_hash_set<const HloComputation*> computations_not_to_fuse;
  for (const auto* computation : result) {
    for (const auto* instr : computation->instructions()) {
      // Don't fuse within called computations, unless they are for control
      // flow. See also fusion_wrapper.cc, which does the same.
      if (HloInstruction::MightHaveCalledComputations(instr->opcode()) &&
          instr->opcode() != HloOpcode::kWhile &&
          instr->opcode() != HloOpcode::kConditional &&
          // No need to add fusion computations, just check the flag.
          instr->opcode() != HloOpcode::kFusion) {
        for (auto* called : instr->called_computations()) {
          computations_not_to_fuse.insert(called);
        }
      }
    }
  }
  result.erase(
      std::remove_if(result.begin(), result.end(),
                     [&](HloComputation* computation) {
                       return computation->IsFusionComputation() ||
                              computations_not_to_fuse.contains(computation);
                     }),
      result.end());
  return result;
}

bool PriorityFusionBase::ConsumeFuelForFusion(HloInstruction* producer,
                                              HloInstruction* consumer) {
  return xla::ConsumeFuel(name(), /*ran_out_of_fuel_msg=*/[&] {
    return absl::StrFormat("Not fusing producer %s with consumer %s",
                           producer->name(), consumer->name());
  });
}

absl::StatusOr<bool> PriorityFusionBase::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  for (auto* computation :
       GetFusibleComputations(*module, execution_threads)) {
    CHECK(!computation->IsFusionComputation());

    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<PriorityFusionQueueBase> fusion_queue,
                          CreateQueue(computation));

    while (fusion_queue->DequeueNextProducer()) {
      HloInstruction* producer = fusion_queue->current_producer();

      auto preferred_consumer = fusion_queue->GetPreferredConsumer(producer);
      bool use_multi_output_fusion = preferred_consumer.has_value();
      std::vector<HloInstruction*> consumers =
          fusion_queue->current_consumers();

      // Fusing detaches instructions from the computation, and a detached
      // instruction can no longer be asked for its unique id. Snapshot the ids
      // now, while everything is still attached.
      int64_t producer_pre_fusion_id = producer->unique_id();
      std::vector<int64_t> consumer_pre_fusion_ids;
      consumer_pre_fusion_ids.reserve(consumers.size());
      for (auto* consumer : consumers) {
        consumer_pre_fusion_ids.push_back(consumer->unique_id());
      }

      for (auto* consumer : consumers) {
        // Don't fuse into a lone bitcast. CanFuseWithAllNonBitcastUsers()
        // ignores bitcast users, so this has to be checked here.
        if (fusion_queue->IsFusibleBitcast(*consumer)) {
          continue;
        }
        if (!ConsumeFuelForFusion(producer, consumer)) {
          continue;
        }

        VLOG(5) << "next: " << consumer->name() << "(" << consumer << ") + "
                << producer->name() << "(" << producer << ")";

        int64_t consumer_operand_index = consumer->operand_index(producer);
        int64_t consumer_pre_fusion_id = consumer->unique_id();
        fusion_queue->PreFusion(producer, consumer);
        HloInstruction* fusion_instruction =
            Fuse(producer, consumer, use_multi_output_fusion);
        fusion_queue->OnFusingInstruction(
            fusion_instruction, producer, consumer, consumer_operand_index,
            consumer_pre_fusion_id, use_multi_output_fusion);

        changed = true;
      }

      fusion_queue->PrepareForPriorityUpdate();
      if (use_multi_output_fusion || producer->user_count() == 0) {
        fusion_queue->InvalidateCaches(producer, producer_pre_fusion_id);
        fusion_queue->RemoveInstruction(producer);
        // With multi-output fusion `producer` has already been removed from the
        // computation by Fuse().
        if (!use_multi_output_fusion) {
          producer->DetachFromOperandsAndUsers();
          ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(producer));
        }
      }

      for (size_t i = 0; i < consumers.size(); ++i) {
        fusion_queue->InvalidateCaches(consumers[i], consumer_pre_fusion_ids[i]);
      }
      ABSL_RETURN_IF_ERROR(fusion_queue->UpdatePriorities());
    }

    // Fuse all small constants.
    //
    // Small constants should be fused, because they can be folded and codegened
    // efficiently. Fusing large constants doesn't give much benefit, because
    // they're treated like parameters and read from memory anyway. Fusing and
    // duplicating large constants can, however, cause problems when dumping HLO
    // and parsing it back, because the duplicated constants will then be filled
    // with different data.
    std::vector<HloInstruction*> constants;
    for (auto* instruction : computation->instructions()) {
      if (IsSmallConstant(instruction)) {
        constants.push_back(instruction);
      }
    }

    for (auto* constant : constants) {
      auto users = constant->users();
      for (auto* user : users) {
        if (CanFuseConstant(constant, user)) {
          Fuse(constant, user);
          changed = true;
        }
      }
    }
  }

  return changed;
}

HloInstruction* PriorityFusionBase::Fuse(HloInstruction* producer,
                                         HloInstruction* consumer,
                                         bool use_multi_output_fusion) {
  VLOG(2) << "Fusing " << producer->ToString() << " into "
          << consumer->ToString();

  HloComputation* computation = consumer->parent();
  auto kind = ChooseKind(producer, consumer);
  HloInstruction* fusion_instruction = consumer;

  if (HloPredicateIsNotOp<HloOpcode::kFusion>(fusion_instruction)) {
    fusion_instruction = computation->AddInstruction(
        HloInstruction::CreateFusion(consumer->shape(), kind, consumer));
    CHECK_OK(computation->ReplaceInstruction(consumer, fusion_instruction));
  } else if (kind != fusion_instruction->fusion_kind()) {
    fusion_instruction->set_fusion_kind(kind);
  }

  fusion_instruction->set_called_computations_execution_thread(
      computation->execution_thread());

  if (HloPredicateIsOp<HloOpcode::kFusion>(producer)) {
    if (use_multi_output_fusion) {
      fusion_instruction->MergeFusionInstructionIntoMultiOutput(producer);
    } else {
      fusion_instruction->MergeFusionInstruction(producer);
    }
  } else {
    if (use_multi_output_fusion) {
      fusion_instruction->FuseInstructionIntoMultiOutput(producer);
      // MergeFusionInstructionIntoMultiOutput already removes `producer` from
      // the computation. Do the same here, so that we keep the invariant that
      // the producer has been cleaned up when multi-output fusion is used.
      CHECK_EQ(0, producer->user_count());
      CHECK_OK(producer->parent()->RemoveInstruction(producer));
    } else {
      fusion_instruction->FuseInstruction(producer);
    }
  }

  if (fusion_instruction != consumer) {
    VLOG(2) << "       created new fusion: " << fusion_instruction->ToString();
  }

  return fusion_instruction;
}

}  // namespace xla
