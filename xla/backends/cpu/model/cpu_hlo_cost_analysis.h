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

#ifndef XLA_BACKENDS_CPU_MODEL_CPU_HLO_COST_ANALYSIS_H_
#define XLA_BACKENDS_CPU_MODEL_CPU_HLO_COST_ANALYSIS_H_

#include <cstdint>

#include "absl/status/status.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/service/hlo_cost_analysis.h"

namespace xla::cpu {

// Cost analysis for XLA:CPU, in the same shape as GpuHloCostAnalysis: it counts
// flops / transcendentals / bytes per instruction, and CpuPerformanceModel
// turns those counts into a time.
//
// HloCostAnalysis already does most of this correctly, including splitting
// transcendentals out from plain flops. The two places where the generic count
// misprices CPU code badly enough to change a fusion decision are:
//
//   1. Elementwise ops whose CPU lowering is far more than one instruction.
//      HloCostAnalysis charges one flop per output element for everything not
//      on its transcendental list, so an integer divide by a non-constant and
//      an f32->bf16 convert both come out as cheap as an add.
//      CpuInstructionFusion::IsExpensive() already encodes which ops are really
//      expensive on CPU -- that table is the best existing source of CPU op
//      costs -- and this class promotes that boolean into a weight.
//
//   2. Custom calls. HloCostAnalysis marks an unrecognised custom call's flops
//      and bytes as -1 ("unknown"), which is a fine signal but a terrible
//      number: it makes a fusion containing one look *negatively* expensive
//      once the properties are summed. We substitute a shape-derived,
//      memory-bound estimate.
//
// Note that CPU library ops do NOT come through HandleCustomCall: the oneDNN
// and XNNPACK rewrites (LibraryRewriter) produce kFusion instructions with
// FusionKind::kCustom wrapping a real kDot or kConvolution, which
// HloCostAnalysis costs correctly by walking the fused computation.
class CpuHloCostAnalysis : public HloCostAnalysis {
 public:
  explicit CpuHloCostAnalysis(const Options& options)
      : HloCostAnalysis(options) {}

  absl::Status HandleElementwiseOp(const HloInstruction* hlo) override;
  absl::Status HandleCustomCall(const HloInstruction* custom_call) override;

  // How many flop-equivalents one element of `hlo` costs on CPU: 1 for the ops
  // that lower to a single vectorised instruction, more for the ops
  // CpuInstructionFusion::IsExpensive() flags as expensive but that
  // HloCostAnalysis does not already count as transcendental. Returns 1 for
  // anything that is not elementwise.
  static int64_t CpuFlopsPerElement(const HloInstruction& hlo);

 protected:
  std::unique_ptr<HloCostAnalysis> CreateNestedCostAnalysis() override;
};

}  // namespace xla::cpu

#endif  // XLA_BACKENDS_CPU_MODEL_CPU_HLO_COST_ANALYSIS_H_
