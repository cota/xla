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

#ifndef XLA_BACKENDS_GPU_TRANSFORMS_PRIORITY_FUSION_H_
#define XLA_BACKENDS_GPU_TRANSFORMS_PRIORITY_FUSION_H_

#include <memory>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/transforms/priority_fusion_base.h"
#include "xla/service/gpu/fusion_deduplication_cache.h"
#include "xla/service/gpu/fusion_process_dump.pb.h"
#include "xla/service/gpu/model/fusion_analysis_cache.h"
#include "xla/service/gpu/model/gpu_hlo_cost_analysis.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/service/instruction_fusion.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

// PriorityFusion is the main fusion pass for XLA:GPU. The mechanism -- price
// every fusible producer with a cost model, keep the producers in a max
// priority queue, fuse the best one into all of its consumers, recompute the
// priorities of the neighbours -- lives in PriorityFusionBase; see
// xla/hlo/transforms/priority_fusion_base.h for the full description of the
// algorithm.
//
// This class supplies the GPU-specific parts: what is fusible, whether a
// producer-consumer pair can be emitted (including via Triton), what a fusion
// is worth according to CombinedGpuPerformanceModel, Triton multi-output
// fusion, block-level parameters, and the FusionProcessDumpProto trace.
class PriorityFusion : public PriorityFusionBase {
 public:
  PriorityFusion(tsl::thread::ThreadPool* thread_pool,
                 const se::DeviceDescription& device,
                 const AliasInfo* alias_info,
                 GpuHloCostAnalysis::Options cost_analysis_options,
                 mlir::MLIRContext* mlir_context)
      : thread_pool_(thread_pool),
        device_info_(device),
        alias_info_(alias_info),
        cost_analysis_options_(std::move(cost_analysis_options)),
        fusion_analysis_cache_(device_info_),
        mlir_context_(mlir_context) {}

  absl::string_view name() const override { return "priority-fusion"; }

 protected:
  absl::StatusOr<std::unique_ptr<PriorityFusionQueueBase>> CreateQueue(
      HloComputation* computation) override;

  HloInstruction::FusionKind ChooseKind(
      const HloInstruction* producer, const HloInstruction* consumer) override;

  // Returns the decision if the constant can be fused into the user.
  FusionDecision CanFuseConstant(const HloInstruction* constant,
                                 const HloInstruction* user) override;

  std::vector<HloComputation*> GetFusibleComputations(
      const HloModule& module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  tsl::thread::ThreadPool* thread_pool_;
  se::DeviceDescription device_info_;
  const AliasInfo* alias_info_;

  // Cost model options that defines priorities in the queue.
  GpuHloCostAnalysis::Options cost_analysis_options_;

  // Proto with structured logs of fusion decisions. Used only for debugging. If
  // null, logging is disabled.
  std::unique_ptr<FusionProcessDumpProto> fusion_process_dump_;

  // Feeds `fusion_process_dump_`. Null when dumping is disabled.
  std::unique_ptr<PriorityFusionLogger> logger_;

  HloFusionAnalysisCache fusion_analysis_cache_;

  mlir::MLIRContext* mlir_context_;

  // Per-module state, set up by RunImpl() before the queues are created and
  // shared by all of them.
  std::unique_ptr<FusionDeduplicationCache> fusion_deduplication_cache_;
  bool triton_heroless_fusion_enabled_ = false;
  bool use_experimental_tiling_ = false;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_TRANSFORMS_PRIORITY_FUSION_H_
