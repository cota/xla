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

#ifndef XLA_BACKENDS_CPU_TRANSFORMS_CPU_PRIORITY_FUSION_H_
#define XLA_BACKENDS_CPU_TRANSFORMS_CPU_PRIORITY_FUSION_H_

#include <memory>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/cpu/model/cpu_performance_model.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/transforms/priority_fusion_base.h"
#include "xla/service/instruction_fusion.h"
#include "xla/tsl/platform/threadpool.h"

namespace xla::cpu {

// Cost-model-driven fusion for XLA:CPU, the alternative to
// CpuInstructionFusion. The mechanism -- price every fusible producer, keep
// them in a max priority queue, fuse the best one into all of its consumers --
// is PriorityFusionBase; see xla/hlo/transforms/priority_fusion_base.h. This
// class supplies the CPU-specific parts: what CPU can loop-fuse, the vetoes
// CpuInstructionFusion accumulated over the years, output fusion for dot+add,
// and the CPU cost model from xla/backends/cpu/model.
//
// Selected by options::UsePriorityFusion(config), i.e.
// XLA_FLAGS=--xla_backend_extra_options=xla_cpu_priority_fusion=true.
// Off by default; CpuInstructionFusion remains the default pass and keeps its
// own tests.
class CpuPriorityFusion : public PriorityFusionBase {
 public:
  // `may_duplicate` mirrors CpuInstructionFusion's constructor argument: it is
  // false when multi-output fusion is enabled, because CpuMultiOutputFusion
  // runs afterwards and wants the un-duplicated graph. Under a cost model,
  // duplication is normally an outcome rather than a switch, so this becomes a
  // hard veto on fusing any producer with more than one user.
  CpuPriorityFusion(const AliasInfo* alias_info, bool may_duplicate,
                    tsl::thread::ThreadPool* thread_pool = nullptr)
      : alias_info_(alias_info),
        may_duplicate_(may_duplicate),
        thread_pool_(thread_pool) {}

  absl::string_view name() const override { return "cpu-priority-fusion"; }

 protected:
  absl::StatusOr<std::unique_ptr<PriorityFusionQueueBase>> CreateQueue(
      HloComputation* computation) override;

  HloInstruction::FusionKind ChooseKind(
      const HloInstruction* producer, const HloInstruction* consumer) override;

  FusionDecision CanFuseConstant(const HloInstruction* constant,
                                 const HloInstruction* user) override;

  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  // Instructions the pass must not touch at all: everything inside a custom
  // fusion, everything inside a custom call's called computation, and the
  // subcomputations of ops the emitters handle themselves. Same set as
  // CpuInstructionFusion::ComputeInstructionsToSkip().
  void ComputeInstructionsToSkip(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads);

  const AliasInfo* alias_info_;
  bool may_duplicate_;
  tsl::thread::ThreadPool* thread_pool_;

  absl::flat_hash_set<const HloInstruction*> instructions_to_skip_;
  CpuCostModelOptions cost_model_options_;
};

}  // namespace xla::cpu

#endif  // XLA_BACKENDS_CPU_TRANSFORMS_CPU_PRIORITY_FUSION_H_
