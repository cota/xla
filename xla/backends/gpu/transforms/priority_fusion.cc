/* Copyright 2017 The OpenXLA Authors.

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

#include "xla/backends/gpu/transforms/priority_fusion.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/codegen/triton/support.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instruction_utils.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/transforms/priority_fusion_base.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/service/dump.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/fusion_deduplication_cache.h"
#include "xla/service/gpu/fusion_process_dump.pb.h"
#include "xla/service/gpu/gpu_fusible.h"
#include "xla/service/gpu/hlo_fusion_analysis.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/service/gpu/model/block_level_parameters.h"
#include "xla/service/gpu/model/combined_gpu_performance_model.h"
#include "xla/service/gpu/model/fusion_analysis_cache.h"
#include "xla/service/gpu/model/gpu_hlo_cost_analysis.h"
#include "xla/service/gpu/model/gpu_indexing_performance_model.h"
#include "xla/service/gpu/model/gpu_performance_model.h"
#include "xla/service/gpu/model/gpu_performance_model_base.h"
#include "xla/service/gpu/model/triton_emitter_constraints.h"
#include "xla/service/hlo_graph_dumper.h"
#include "xla/service/instruction_fusion.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/platform/threadpool.h"

namespace xla {
namespace gpu {

namespace {

// Bitcasts are fusible if they don't change the bit width. Same rule as
// PriorityFusionQueueBase::IsFusibleBitcast(), repeated here because IsFusible()
// below is also used as a free function, outside the queue.
bool IsFusibleBitcast(const HloInstruction& instr) {
  return instr.opcode() == HloOpcode::kBitcast &&
         hlo_instruction_utils::KeepsBitwidth(instr);
}

bool IsFusible(const HloInstruction& instr) {
  // Side-effecting operations are not fusible.
  if (!instr.IsFusible()) {
    return false;
  }

  // Element-wise operations are always fusible.
  if (instr.IsElementwise()) {
    return true;
  }

  // Bitcasts are fusible if they don't change the bit width.
  if (IsFusibleBitcast(instr)) {
    return true;
  }

  // Other non-elementwise ops also supported by elemental fusion.
  switch (instr.opcode()) {
    case HloOpcode::kFusion:
      return IsGenericTritonFusion(instr) ||
             instr.fusion_kind() != HloInstruction::FusionKind::kCustom;
    case HloOpcode::kCopy:
    case HloOpcode::kIota:
    case HloOpcode::kConstant:
    case HloOpcode::kReduce:
    case HloOpcode::kBroadcast:
    case HloOpcode::kConcatenate:
    case HloOpcode::kDynamicSlice:
    case HloOpcode::kDynamicUpdateSlice:
    case HloOpcode::kGather:
    case HloOpcode::kPad:
    case HloOpcode::kReduceWindow:
    case HloOpcode::kReshape:
    case HloOpcode::kReverse:
    case HloOpcode::kScatter:
    case HloOpcode::kSlice:
    case HloOpcode::kTranspose:
      return true;
    default:
      return false;
  }
}

// Returns a GpuBackendConfig proto for a Triton fusion with the given
// BlockLevelParameters.
GpuBackendConfig GetTritonGpuBackendConfig(
    const BlockLevelParameters& block_level_parameters) {
  GpuBackendConfig gpu_backend_config;
  gpu_backend_config.mutable_fusion_backend_config()->set_kind(
      kTritonFusionKind);
  *gpu_backend_config.mutable_fusion_backend_config()
       ->mutable_block_level_fusion_config() =
      block_level_parameters.ToBlockLevelFusionConfig();
  return gpu_backend_config;
}

// Writes the pass's decisions into a FusionProcessDumpProto.
class FusionProcessDumpLogger : public PriorityFusionLogger {
 public:
  explicit FusionProcessDumpLogger(FusionProcessDumpProto* dump)
      : dump_(dump) {}

  void LogFusion(const HloInstruction& fusion, const HloInstruction& producer,
                 const HloInstruction& consumer) override {
    absl::MutexLock lock(mutex_);
    auto* fusion_step = dump_->add_fusion_steps()->mutable_fusion();

    // Explicit std::string is needed for OSS proto implementation.
    fusion_step->set_fusion_name(std::string(fusion.name()));
    fusion_step->set_producer_name(std::string(producer.name()));
    fusion_step->set_consumer_name(std::string(consumer.name()));
  }

  void LogProducerIneligible(const HloInstruction& producer,
                             absl::string_view reason) override {
    absl::MutexLock lock(mutex_);
    auto* step = dump_->add_fusion_steps()->mutable_producer_ineligible();
    step->set_producer_name(std::string(producer.name()));
    step->set_reason(std::string(reason));
  }

  void LogPriorityUpdate(const HloInstruction& producer,
                         absl::Duration time_fused,
                         absl::Duration time_unfused) override {
    absl::MutexLock lock(mutex_);
    auto* step = dump_->add_fusion_steps()->mutable_update_priority();
    step->set_producer_name(std::string(producer.name()));
    for (auto* consumer : producer.users()) {
      step->add_consumer_names(std::string(consumer->name()));
    }
    step->set_us_fused(absl::ToDoubleMicroseconds(time_fused));
    step->set_us_unfused(absl::ToDoubleMicroseconds(time_unfused));
  }

 private:
  FusionProcessDumpProto* dump_ ABSL_GUARDED_BY(mutex_);
  absl::Mutex mutex_;
};

// The GPU flavour of the priority queue. Everything here is either a GPU
// fusibility rule, a call into the GPU performance model, or Triton-specific
// bookkeeping; the queue itself lives in PriorityFusionQueueBase.
class PriorityFusionQueue : public PriorityFusionQueueBase {
 public:
  PriorityFusionQueue(HloComputation* computation,
                      std::unique_ptr<GpuHloCostAnalysis> cost_analysis,
                      const GpuHloCostAnalysis::Options& cost_analysis_options,
                      const se::DeviceDescription* device_info,
                      PriorityFusionLogger* logger,
                      tsl::thread::ThreadPool* thread_pool,
                      mlir::MLIRContext* mlir_context,
                      HloFusionAnalysisCache& fusion_analysis_cache,
                      FusionDeduplicationCache& fusion_deduplication_cache,
                      bool triton_heroless_fusion_enabled,
                      const AliasInfo* alias_info, bool use_experimental_tiling)
      : PriorityFusionQueueBase(computation, cost_analysis.get(), thread_pool,
                                logger),
        device_info_(device_info),
        cost_analysis_(std::move(cost_analysis)),
        combined_gpu_performance_model_(
            *device_info, fusion_analysis_cache, *mlir_context,
            cost_analysis_options.shape_size, use_experimental_tiling,
            computation->parent()
                ->config()
                .debug_options()
                .xla_gpu_experimental_enable_same_shape_multi_output_fusion()),
        fusion_analysis_cache_(fusion_analysis_cache),
        fusion_deduplication_cache_(fusion_deduplication_cache),
        fusion_info_cache_(*device_info),
        triton_heroless_fusion_enabled_(triton_heroless_fusion_enabled),
        alias_info_(alias_info) {}

  std::optional<HloInstruction*> GetPreferredConsumer(
      HloInstruction* producer) override {
    absl::MutexLock lock(preferred_consumer_mutex_);
    auto it = preferred_consumer_.find(producer);
    if (it == preferred_consumer_.end()) {
      return std::nullopt;
    }
    return it->second;
  }

  void OnFusingInstruction(HloInstruction* fusion,
                           HloInstruction* original_producer,
                           HloInstruction* original_consumer,
                           int64_t original_consumer_operand_index,
                           int64_t original_consumer_unique_id,
                           bool use_multi_output_fusion) override {
    // If the cost model found a tiling for this producer-consumer pair, the
    // fusion is a Triton fusion and carries the block-level parameters.
    auto block_config_it = block_level_parameters_map_.find(original_consumer);
    if (block_config_it != block_level_parameters_map_.end()) {
      CHECK_OK(fusion->set_backend_config(
          GetTritonGpuBackendConfig(block_config_it->second)));
      fusion->set_fusion_kind(HloInstruction::FusionKind::kCustom);
    }

    {
      absl::MutexLock lock(fusion_deduplication_cache_mutex_);
      fusion_deduplication_cache_.UpdateFusedInstructionId(
          fusion, original_producer, original_consumer,
          original_consumer_operand_index, use_multi_output_fusion);
    }

    PriorityFusionQueueBase::OnFusingInstruction(
        fusion, original_producer, original_consumer,
        original_consumer_operand_index, original_consumer_unique_id,
        use_multi_output_fusion);

    if (fusion == original_consumer) {
      // We need to check again whether we can use `original_consumer` as a
      // producer for a ProducerConsumer multi-output fusion.
      absl::MutexLock lock(preferred_consumer_mutex_);
      preferred_consumer_.erase(original_consumer);
    } else {
      fusion_analysis_cache_.Invalidate(original_consumer_unique_id);
    }

    // We may need to reset `preferred_consumer_` for the fusion's operands, as
    // we don't know yet whether that fusion would still be valid.
    absl::MutexLock lock(preferred_consumer_mutex_);
    for (HloInstruction* operand : fusion->operands()) {
      auto it = preferred_consumer_.find(operand);
      if (it != preferred_consumer_.end() && it->second == original_consumer) {
        preferred_consumer_.erase(it);
      }
    }
    // TODO(b/390559452): For multi-output fusion, we would also need to update
    // the priorities of the other consumers of `producer` with which we did not
    // fuse. For now, as we only allow multi-output fusion if there is just a
    // single fusible consumer, this is not needed.
  }

  void RemoveInstruction(HloInstruction* instruction) override {
    bool was_queued = GetCurrentPriority(instruction).has_value();
    PriorityFusionQueueBase::RemoveInstruction(instruction);
    if (was_queued) {
      absl::MutexLock lock(preferred_consumer_mutex_);
      preferred_consumer_.erase(instruction);
    }
  }

  void PrepareForPriorityUpdate() override {
    operands_to_removed_consumers_runtimes_.clear();
    ComputeRuntimesOfRemovedConsumers();
  }

 protected:
  void OnProducerDequeued() override {
    block_level_parameters_map_ = GetCurrentBlockLevelParametersMap(
        GetPreferredConsumer(current_producer()).has_value());
  }

  bool IsFusible(const HloInstruction& instr) override {
    return gpu::IsFusible(instr);
  }

  absl::Status PrimeCostModel(HloInstruction* producer) override {
    if (!IsFusible(*producer)) {
      return absl::OkStatus();
    }

    // Discard the result, we only care about ensuring that the cost model's
    // cache contains the entry for the producer.
    return combined_gpu_performance_model_
        .EstimateRunTimeForInstruction(producer, cost_analysis_.get())
        .status();
  }

  void InvalidateBackendCaches(HloInstruction* instruction,
                               int64_t unique_id) override {
    combined_gpu_performance_model_.Invalidate(*instruction);
    fusion_info_cache_.Invalidate(instruction);
    fusion_analysis_cache_.Invalidate(unique_id);
  }

  absl::StatusOr<Priority> EstimateBenefit(
      HloInstruction* producer,
      absl::Span<HloInstruction* const> consumers) override {
    ABSL_ASSIGN_OR_RETURN(CombinedGpuPerformanceModel::RunTimes run_times,
                          combined_gpu_performance_model_.EstimateRunTimes(
                              producer, cost_analysis_.get(), consumers));
    if (logger() != nullptr) {
      logger()->LogPriorityUpdate(*producer, run_times.time_fused,
                                  run_times.time_unfused);
    }
    return run_times.time_unfused - run_times.time_fused;
  }

  // Returns the priority of the producer based on its current operands and
  // users. On top of the generic policy this adds the Triton multi-output
  // fusion fallback and the incremental priority update.
  absl::StatusOr<Priority> CalculateProducerPriority(
      HloInstruction* producer) override {
    // First cleanup any potentially remaining preferred consumer. We will
    // recompute it here.
    {
      absl::MutexLock lock(preferred_consumer_mutex_);
      preferred_consumer_.erase(producer);
    }
    // Bitcasts should always be fused first, since they are no-ops.
    if (IsFusibleBitcast(*producer)) {
      return absl::InfiniteDuration();
    }
    // We always fuse constants, but the cost model doesn't handle them very
    // well: fusing constants changes costs significantly. Also, there's no
    // point recomputing priorities. Therefore, we fuse all of them at the end.
    if (HloPredicateIsOp<HloOpcode::kConstant>(producer)) {
      return -absl::InfiniteDuration();
    }

    if (auto fusion_decision = CanFuseWithAllNonBitcastUsers(producer);
        !fusion_decision) {
      // If we cannot fuse `producer` into all non-bitcast consumers, try
      // Triton multi-output fusion next.
      std::vector<HloInstruction*> possible_consumers =
          FindPossibleConsumersForTritonMultiOutputFusion(producer);
      if (CanFuseTritonMultiOutputWithSingleUser(producer,
                                                 possible_consumers)) {
        ABSL_ASSIGN_OR_RETURN(CombinedGpuPerformanceModel::RunTimes run_times,
                              combined_gpu_performance_model_.EstimateRunTimes(
                                  producer, cost_analysis_.get(),
                                  /*fused_consumers=*/possible_consumers));
        absl::MutexLock lock(preferred_consumer_mutex_);
        preferred_consumer_[producer] = possible_consumers[0];
        return run_times.time_unfused - run_times.time_fused;
      }
      // Don't fuse if we can't fuse in all users.
      LogProducerIneligible(producer, fusion_decision);
      return -absl::InfiniteDuration();
    }

    auto removed_consumers_runtime_it =
        operands_to_removed_consumers_runtimes_.find(producer);
    if (removed_consumers_runtime_it ==
        operands_to_removed_consumers_runtimes_.end()) {
      // Note that the performance model cache may contain a runtime estimate
      // from the Triton cost model.
      return EstimateBenefit(producer, producer->users());
    }

    // Incremental update: price only the consumers the producer has gained
    // since the last update and subtract what the consumers it lost were
    // worth, instead of repricing the whole neighbourhood.
    ABSL_ASSIGN_OR_RETURN(
        CombinedGpuPerformanceModel::RunTimes run_times,
        combined_gpu_performance_model_.EstimateRunTimes(
            producer, cost_analysis_.get(), NewConsumersOf(producer)));
    const GpuPerformanceModel::RunTimes& removed_consumers_runtime =
        removed_consumers_runtime_it->second;
    run_times.time_unfused -= removed_consumers_runtime.time_unfused;
    run_times.time_fused -= removed_consumers_runtime.time_fused;

    std::optional<Priority> current_priority = GetCurrentPriority(producer);
    CHECK(current_priority.has_value())
        << "An incremental update requires a previously computed priority.";

    if (logger() != nullptr) {
      logger()->LogPriorityUpdate(*producer, run_times.time_fused,
                                  run_times.time_unfused);
    }
    return *current_priority + run_times.time_unfused - run_times.time_fused;
  }

  FusionDecision CanFuse(HloInstruction* producer,
                         HloInstruction* consumer) override {
    // Don't fuse across a root instruction. There are situations when a root
    // instruction is not the last in the computation. Instructions after the
    // root are not necessary dead. They can be inputs to instructions with side
    // effects, like outfeed.
    if (producer == producer->parent()->root_instruction()) {
      return FusionDecision::Forbid(
          "not fusing into the output of the root instruction");
    }

    if (!IsFusible(*producer)) {
      return FusionDecision::Forbid("the producer is not fusible");
    }

    if (!IsFusible(*consumer)) {
      return FusionDecision::Forbid("the consumer is not fusible");
    }

    // Fusing with Triton is our preferred choice. If the producer-consumer
    // fusion is supported by Triton and all necessary flags are enabled, the
    // result will be a Triton fusion. If either `producer` or `consumer` is
    // already a Triton fusion, we can fuse only if the result will also be a
    // Triton fusion.
    //
    // Otherwise, we'll check if the fusion is supported by the emitter.
    FusionDecision can_fuse_triton = CanFuseTriton(producer, consumer);
    if (IsGenericTritonFusion(*producer) || IsGenericTritonFusion(*consumer) ||
        can_fuse_triton) {
      return can_fuse_triton;
    }

    if (dump_fusion_visualization()) {
      RegisterFusionState(
          *computation(),
          absl::StrCat("Cannot fuse producer |", producer->name(),
                       "| with consumer |", consumer->name(),
                       "| using Triton (will try fallback): ",
                       can_fuse_triton.Explain()),
          *consumer, producer);
    }

    if (IsFusibleBitcast(*consumer)) {
      return FusionDecision::Forbid(
          "not fusing into a single bitcast as consumer");
    }

    // Scatter is special as it has no elemental version but is still input
    // fusible. Block attempts to create scatter fusions we can't codegen.
    if (auto can_fuse = CanEmitInputFusedScatter(*producer, *consumer);
        !can_fuse) {
      return can_fuse;
    }

    // Avoid fusing reduce into reduce. Our cost model doesn't currently
    // understand this case due to a lack of tiling analysis.
    // TODO(b/312200883): Remove this.
    auto contains_significant_reduce = [&](const HloInstruction* instr) {
      auto fusion = HloFusionAdaptor::ForInstruction(instr);
      return HloAnyOf(*fusion, [](auto node) {
        if (!(node.opcode() == HloOpcode::kReduce && node.shape().IsArray())) {
          return false;
        }

        int64_t reduction_size =
            ShapeUtil::ElementsIn(node.instruction().operand(0)->shape()) /
            ShapeUtil::ElementsIn(node.shape());

        // Small reductions are emitted using the elemental emitter anyway.
        return reduction_size >= 16;
      });
    };
    if (contains_significant_reduce(producer) &&
        contains_significant_reduce(consumer)) {
      return FusionDecision::Forbid(
          "both the producer and the consumer contain a reduce");
    }

    // Avoid doing fusions into the output of an "input" fusion when it would
    // switch it to the loop emitter. This often occurs during epilog fusion for
    // reductions, which suffer from limited emitter support.
    // TODO(b/312686229): Cost model should handle this.
    const auto& analysis = fusion_analysis_cache_.Get(*producer);
    if (analysis.emitter_fusion_kind() ==
        HloFusionAnalysis::EmitterFusionKind::kReduction) {
      const auto& analysis_fused =
          fusion_analysis_cache_.Get(*producer, *consumer);
      if (analysis_fused.emitter_fusion_kind() ==
          HloFusionAnalysis::EmitterFusionKind::kLoop) {
        return FusionDecision::Forbid(
            "fusion into output of a reduce fusion would create a loop fusion");
      }
    }

    // Avoid cases where we'd create a fusion that hit limitations in ptxas.
    // Would be nice to model this with cost instead.
    if (auto fits_budget = FusionFitsInBudget(
            *consumer, *producer, *device_info_,
            /*is_consumer_producer_fusion=*/true, &fusion_info_cache_);
        !fits_budget) {
      return fits_budget;
    }

    // Also check that our emitter can handle the fusion node. We currently can
    // have exponential time/memory requirements for emitting certain fusion
    // kernels, in which case we don't want to fuse.
    // TODO(b/119692968): Remove this once we have fixed our fusion emitter.
    if (cost_analysis_->ProducerConsumerMergedTooLarge(*producer, *consumer)) {
      return FusionDecision::Forbid(
          "the fusion would result in an overly large code duplication");
    }

    return InstructionFusion::ShouldFuseInPlaceOp(producer, consumer,
                                                  alias_info_, std::nullopt);
  }

 private:
  FusionDecision IsTritonSupported(const HloInstruction& instruction) {
    if (IsGenericTritonFusion(instruction)) {
      return FusionDecision::Allow();
    }

    if (instruction.opcode() != HloOpcode::kFusion) {
      return IsTritonSupportedInstruction(
          instruction, device_info_->gpu_compute_capability());
    }

    for (const HloInstruction* instruction :
         instruction.fused_instructions_computation()->instructions()) {
      if (auto codegen_decision = IsTritonSupportedInstruction(
              *instruction, device_info_->gpu_compute_capability());
          !codegen_decision) {
        return codegen_decision;
      }
    }

    return FusionDecision::Allow();
  }

  TiledRunTimeDataOrError GetTiledRunTimeDataCached(
      const HloInstruction* producer, const HloInstruction* consumer,
      bool use_multi_output_fusion = false) {
    FusionDeduplicationCache::FusionId fusion_id = [&]() {
      absl::MutexLock lock(fusion_deduplication_cache_mutex_);
      return fusion_deduplication_cache_.GetFusionId(producer, consumer,
                                                     use_multi_output_fusion);
    }();

    {
      absl::MutexLock lock(tiled_run_time_data_cache_mutex_);

      auto it = tiled_run_time_data_cache_.find(fusion_id);
      if (it != tiled_run_time_data_cache_.end()) {
        return it->second;
      }
    }

    auto fusion = HloFusionAdaptor::ForProducerConsumer(
        producer, consumer, use_multi_output_fusion);

    absl::StatusOr<TiledRunTimeDataOrError> result_or_status =
        combined_gpu_performance_model_.TryFindBestTilingForFusion(*fusion);

    // Convert absl::Status into FusionDecision. We don't distinguish between
    // status and FusionDecision here, because both indicate that tile analysis
    // failed and we shouldn't fuse.
    TiledRunTimeDataOrError tiled_run_time_data_or_error =
        [&]() -> TiledRunTimeDataOrError {
      if (result_or_status.ok()) {
        return *result_or_status;
      }
      return FusionDecision::Forbid(
          absl::StrCat("TiledRunTimeDataOrError return status: ",
                       result_or_status.status().message()));
    }();

    if (const auto* fusion_decision =
            std::get_if<FusionDecision>(&tiled_run_time_data_or_error)) {
      tiled_run_time_data_or_error = FusionDecision::Forbid(
          absl::StrCat("Fusion can not be tiled with SymbolicTileAnalysis: ",
                       fusion_decision->Explain()));
    }

    absl::MutexLock lock(tiled_run_time_data_cache_mutex_);
    tiled_run_time_data_cache_.emplace(fusion_id, tiled_run_time_data_or_error);
    return tiled_run_time_data_or_error;
  }

  FusionDecision CanFuseTriton(HloInstruction* producer,
                               HloInstruction* consumer,
                               bool use_multi_output_fusion = false) {
    if (!IsFusible(*producer)) {
      return FusionDecision::Forbid("the producer is not fusible");
    }

    if (!IsFusible(*consumer)) {
      return FusionDecision::Forbid("the consumer is not fusible");
    }

    if (!(IsGenericTritonFusion(*producer) ||
          IsGenericTritonFusion(*consumer) ||
          triton_heroless_fusion_enabled_)) {
      return FusionDecision::Forbid("triton heroless fusion is not enabled");
    }

    if (auto fusion_decision = IsTritonSupported(*producer); !fusion_decision) {
      return fusion_decision;
    }

    if (auto fusion_decision = IsTritonSupported(*consumer); !fusion_decision) {
      return fusion_decision;
    }

    // Avoid cases where we'd create a fusion that hit limitations in ptxas
    // regarding the maximum number of parameters that can be passed to a
    // kernel.
    if (auto fits_budget = FusionFitsInParameterLimit(
            *consumer, *producer, /*is_consumer_producer_fusion=*/true);
        !fits_budget) {
      return fits_budget;
    }

    TiledRunTimeDataOrError tiled_run_time_data_or_error =
        GetTiledRunTimeDataCached(producer, consumer, use_multi_output_fusion);

    if (const auto* fusion_decision =
            std::get_if<FusionDecision>(&tiled_run_time_data_or_error)) {
      return *fusion_decision;
    }

    TiledRunTimeData tiled_run_time_data =
        std::get<TiledRunTimeData>(std::move(tiled_run_time_data_or_error));

    // This is our way to pass the runtime estimate to the priority
    // calculation.
    // This is somewhat brittle as we currently don't distinguish between
    // ProducerConsumer fusion where we allow multi-output fusions to be formed,
    // and ProducerConsumer fusion where we don't allow it. Same for the
    // block-level parameters down below. Currently we only try out
    // multi-output fusion if we cannot fuse into all consumers, and it is tried
    // last, so the final cached value should be what we want.
    combined_gpu_performance_model_.GetCache().Set(
        *producer, *consumer, tiled_run_time_data.runtime_data.exec_time);

    return FusionDecision::Allow();
  }

  std::vector<HloInstruction*> FindPossibleConsumersForTritonMultiOutputFusion(
      HloInstruction* producer) {
    bool triton_multi_output_fusion_enabled =
        producer->GetModule()
            ->config()
            .debug_options()
            .xla_gpu_unsupported_enable_triton_multi_output_fusion();
    if (!triton_multi_output_fusion_enabled) {
      return {};
    }
    // Don't fuse across a root instruction. There are situations when a root
    // instruction is not the last in the computation. Instructions after the
    // root are not necessary dead. They can be inputs to instructions with side
    // effects, like outfeed.
    if (producer == producer->parent()->root_instruction()) {
      return {};
    }
    std::vector<HloInstruction*> possible_consumers;
    for (const auto& user : producer->users()) {
      if (IsFusibleBitcast(*user)) {
        continue;
      }
      if (CanFuseTriton(producer, user, /*use_multi_output_fusion=*/true) &&
          !OperandReachableFromProducer(producer, user)) {
        possible_consumers.push_back(user);
      }
    }
    return possible_consumers;
  }

  FusionDecision CanFuseTritonMultiOutputWithSingleUser(
      HloInstruction* producer,
      const std::vector<HloInstruction*>& possible_consumers) {
    if (possible_consumers.empty()) {
      return FusionDecision::Forbid("No users to fuse");
    }

    if (possible_consumers.size() != 1) {
      // TODO(b/390559452): If there are several possible consumers to fuse
      // with, decide which one is best. Also depends on what further fusions
      // might be possible, needs checking the reachability graph.
      return FusionDecision::Forbid("more than one consumer to fuse with");
    }
    return FusionDecision::Allow();
  }

  // Returns a map from consumer to BlockLevelParameters. This is used to
  // determine if a producer-consumer fusion is a Triton fusion.
  absl::flat_hash_map<const HloInstruction*, BlockLevelParameters>
  GetCurrentBlockLevelParametersMap(bool use_multi_output_fusion) {
    absl::flat_hash_map<const HloInstruction*, BlockLevelParameters> result;

    for (const HloInstruction* consumer : current_consumers()) {
      FusionDeduplicationCache::FusionId id;
      {
        absl::MutexLock lock(fusion_deduplication_cache_mutex_);
        id = fusion_deduplication_cache_.GetFusionId(
            current_producer(), consumer, use_multi_output_fusion);
      }

      absl::MutexLock lock(tiled_run_time_data_cache_mutex_);
      auto tiled_rt_data_it = tiled_run_time_data_cache_.find(id);
      if (tiled_rt_data_it != tiled_run_time_data_cache_.end()) {
        if (const auto* tiled_rt_data =
                std::get_if<TiledRunTimeData>(&tiled_rt_data_it->second)) {
          result.insert({consumer, tiled_rt_data->block_level_parameters});
        }
      }
    }

    return result;
  }

  void UpdateRuntimes(
      GpuPerformanceModel::RunTimes& runtimes, const HloInstruction* consumer,
      const absl::flat_hash_map<const HloInstruction*, absl::Duration>&
          original_consumers) {
    auto it = original_consumers.find(consumer);
    if (it != original_consumers.end()) {
      runtimes.time_fused += it->second;
      auto consumer_cache_result =
          combined_gpu_performance_model_.GetCache().Get(*consumer);
      CHECK(consumer_cache_result.has_value());
      runtimes.time_unfused += (*consumer_cache_result).exec_time;
    }
  }

  // Prepare for incremental updates.
  void ComputeRuntimesOfRemovedConsumers() {
    for (HloInstruction* operand : OperandsWithNewConsumers()) {
      // Checks if this producer's priority was calculated before. If so, we can
      // do incremental update here.
      if (!GetCurrentPriority(operand).has_value()) {
        continue;
      }
      // Get all of this producer's original consumers. Bitcast/constant have
      // priority calculated but they don't have cache entries.
      if (!combined_gpu_performance_model_.GetCache().ContainsConsumers(
              *operand)) {
        continue;
      }
      const auto& original_consumers =
          combined_gpu_performance_model_.GetCache().GetAllConsumers(*operand);
      GpuPerformanceModel::RunTimes runtimes;
      for (auto consumer : current_consumers()) {
        UpdateRuntimes(runtimes, consumer, original_consumers);
      }
      UpdateRuntimes(runtimes, current_producer(), original_consumers);
      auto operand_cache_result =
          combined_gpu_performance_model_.GetCache().Get(*operand);
      runtimes.time_unfused += (*operand_cache_result).exec_time +
                               GpuPerformanceModel::kKernelLaunchOverhead;
      operands_to_removed_consumers_runtimes_.emplace(operand, runtimes);
    }
  }

  const se::DeviceDescription* device_info_;

  // Cost Analysis that is used to estimate the cost of a fusion. Owned here;
  // the base class holds a pointer to it.
  std::unique_ptr<GpuHloCostAnalysis> cost_analysis_;

  // Combined performance model.
  CombinedGpuPerformanceModel combined_gpu_performance_model_;

  // Stores a mapping from the producer to the preferred consumer to fuse into.
  // This is only used in case that we want to use ProducerConsumer multi-output
  // fusion.
  absl::flat_hash_map<HloInstruction*, HloInstruction*> preferred_consumer_
      ABSL_GUARDED_BY(preferred_consumer_mutex_);
  absl::Mutex preferred_consumer_mutex_;

  // The runtimes that the current producer's operands lose by having some of
  // their consumers fused away. Valid from PrepareForPriorityUpdate() until the
  // next one.
  absl::flat_hash_map<HloInstruction*, GpuPerformanceModel::RunTimes>
      operands_to_removed_consumers_runtimes_;

  // The block-level parameters of the fusions the current producer is about to
  // take part in. Snapshotted at dequeue time, because it is keyed on fusion
  // ids that are only valid before the fusion happens.
  absl::flat_hash_map<const HloInstruction*, BlockLevelParameters>
      block_level_parameters_map_;

  HloFusionAnalysisCache& fusion_analysis_cache_;

  FusionDeduplicationCache& fusion_deduplication_cache_
      ABSL_GUARDED_BY(fusion_deduplication_cache_mutex_);
  absl::Mutex fusion_deduplication_cache_mutex_;

  absl::flat_hash_map<FusionDeduplicationCache::FusionId,
                      TiledRunTimeDataOrError>
      tiled_run_time_data_cache_
          ABSL_GUARDED_BY(tiled_run_time_data_cache_mutex_);
  absl::Mutex tiled_run_time_data_cache_mutex_;

  // Cache for `FusionFitsInBudget` to avoid recomputing expensive properties
  // like shared memory usage or number of unnested reductions of fusion nodes.
  FusionInfoCache fusion_info_cache_;

  // If true, redirect all fusion decisions to Triton fusion.
  bool triton_heroless_fusion_enabled_;

  const AliasInfo* alias_info_;
};

}  // namespace

absl::StatusOr<std::unique_ptr<PriorityFusionQueueBase>>
PriorityFusion::CreateQueue(HloComputation* computation) {
  auto cost_analysis = std::make_unique<GpuHloCostAnalysis>(
      cost_analysis_options_, device_info_);
  auto queue = std::make_unique<PriorityFusionQueue>(
      computation, std::move(cost_analysis), cost_analysis_options_,
      &device_info_, logger_.get(), thread_pool_, mlir_context_,
      fusion_analysis_cache_, *fusion_deduplication_cache_,
      triton_heroless_fusion_enabled_, alias_info_, use_experimental_tiling_);
  ABSL_RETURN_IF_ERROR(queue->Initialize());
  return queue;
}

std::vector<HloComputation*> PriorityFusion::GetFusibleComputations(
    const HloModule& module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  return gpu::GetFusibleComputations(module, execution_threads);
}

FusionDecision PriorityFusion::CanFuseConstant(const HloInstruction* constant,
                                               const HloInstruction* user) {
  // If user is a scatter, verify that we can fuse the constant correctly.
  if (auto fusion_decision = CanEmitInputFusedScatter(*constant, *user);
      !fusion_decision) {
    return fusion_decision;
  }

  // If user is a Triton fusion, verify that the constant is supported
  // by Triton.
  //
  // Note: `IsFusible` should not be used for Triton fusions. Generally,
  // `IsFusible` returns `false` for Triton fusions, because Triton fusions have
  // kCustom fusion kind, but sometimes `IsFusible` will return `true` if the
  // fusion contains only elementwise instructions.
  // We can always fuse a producer into Triton fusions if the producer is
  // supported by Triton, so it's enough to check if the constant is supported.
  if (IsGenericTritonFusion(*user)) {
    return IsTritonSupportedInstruction(*constant,
                                        device_info_.gpu_compute_capability());
  }

  // Verify that the user is fusible.
  if (!IsFusible(*user)) {
    return FusionDecision::Forbid("User is not fusible");
  }

  return FusionDecision::Allow();
}

absl::StatusOr<bool> PriorityFusion::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  XLA_SCOPED_LOGGING_TIMER("PriorityFusion::RunImpl");
  bool dump_enabled =
      DumpingEnabledForHloPass(name(), module->config().debug_options());
  if (dump_enabled) {
    fusion_process_dump_ = std::make_unique<FusionProcessDumpProto>();
    *fusion_process_dump_->mutable_gpu_device_info() = device_info_.ToProto();
    fusion_process_dump_->set_hlo_module_before_fusion(
        module->ToString(HloPrintOptions::ShortParsable()));
    logger_ =
        std::make_unique<FusionProcessDumpLogger>(fusion_process_dump_.get());
  } else {
    fusion_process_dump_ = nullptr;
    logger_ = nullptr;
  }

  triton_heroless_fusion_enabled_ =
      module->config()
          .debug_options()
          .xla_gpu_experimental_enable_triton_heroless_priority_fusion();

  use_experimental_tiling_ = module->config()
                                 .debug_options()
                                 .xla_gpu_experimental_enable_tiling_propagation();

  fusion_deduplication_cache_ = std::make_unique<FusionDeduplicationCache>(
      FusionDeduplicationCache::Create(*module, IsFusible));

  ABSL_ASSIGN_OR_RETURN(bool changed,
                        PriorityFusionBase::RunImpl(module, execution_threads));

  // FusionAnalysis cache uses unique_id as key. IDs are only unique inside one
  // module. It's important to fully clear the cache if the same instance of the
  // pass will be called on a different module.
  fusion_analysis_cache_.Clear();

  if (dump_enabled) {
    DumpPerModuleProtobufToFile(*module, *fusion_process_dump_,
                                module->config().debug_options(),
                                "priority_fusion_dump");
  }

  return changed;
}

HloInstruction::FusionKind PriorityFusion::ChooseKind(
    const HloInstruction* producer, const HloInstruction* consumer) {
  // Derive kInput/kLoop fusion kinds from fusion analysis. This shouldn't
  // matter but some passes downstream still query these instead of fusion
  // analysis.
  const auto& analysis = fusion_analysis_cache_.Get(*producer, *consumer);
  switch (analysis.emitter_fusion_kind()) {
    case HloFusionAnalysis::EmitterFusionKind::kLoop:
      return HloInstruction::FusionKind::kLoop;
    case HloFusionAnalysis::EmitterFusionKind::kTriton:
    case HloFusionAnalysis::EmitterFusionKind::kCustomFusion:
    case HloFusionAnalysis::EmitterFusionKind::kCuDnn:
    case HloFusionAnalysis::EmitterFusionKind::kSort:
      return HloInstruction::FusionKind::kCustom;
    case HloFusionAnalysis::EmitterFusionKind::kConcatenate:
    case HloFusionAnalysis::EmitterFusionKind::kReduction:
    case HloFusionAnalysis::EmitterFusionKind::kTranspose:
    case HloFusionAnalysis::EmitterFusionKind::kScatter:
      return HloInstruction::FusionKind::kInput;
  }
}

}  // namespace gpu
}  // namespace xla
