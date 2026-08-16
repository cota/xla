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

#include "xla/backends/cpu/model/cpu_hlo_cost_analysis.h"

#include <cstdint>
#include <memory>

#include "absl/status/status.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla::cpu {
namespace {

// Weights below are "how many single-cycle vector instructions is one element
// of this op worth". They are deliberately coarse: the point is to stop the
// cost model treating a vector integer divide like a vector add, not to model
// any particular microarchitecture. Their provenance is
// CpuInstructionFusion::IsExpensive(), which already classifies these ops as
// expensive on CPU.

// A float divide is a long-latency, poorly-pipelined instruction.
constexpr int64_t kFloatDivideFlops = 10;

// x86 has no vector integer divide at all; it is emulated.
constexpr int64_t kIntegerDivideFlops = 20;

// f32 -> bf16 needs the round-to-nearest-even dance plus NaN checks. The
// reverse direction is a shift and stays at 1.
constexpr int64_t kF32ToBf16ConvertFlops = 5;

// Complex abs/sign need a sqrt and a divide; complex multiply is four real
// multiplies and two adds.
constexpr int64_t kComplexAbsFlops = 5;
constexpr int64_t kComplexMultiplyFlops = 6;

// Integer divide by a compile-time constant is strength-reduced to a multiply
// and a couple of shifts, so it is not expensive. Same rule as
// CpuInstructionFusion::IsExpensive().
bool IsDivideByConstant(const HloInstruction& hlo) {
  namespace m = match;
  return Match(hlo.operand(1),
               m::AnyOf<const HloInstruction>(
                   m::ConstantEffectiveScalar(),
                   m::Broadcast(m::ConstantEffectiveScalar())));
}

}  // namespace

int64_t CpuHloCostAnalysis::CpuFlopsPerElement(const HloInstruction& hlo) {
  if (!hlo.IsElementwise()) {
    return 1;
  }
  const bool is_complex = ShapeUtil::ElementIsComplex(hlo.shape());
  const bool is_integral = ShapeUtil::ElementIsIntegral(hlo.shape());

  switch (hlo.opcode()) {
    case HloOpcode::kDivide:
    case HloOpcode::kRemainder:
      if (IsDivideByConstant(hlo)) {
        return 1;
      }
      return is_integral ? kIntegerDivideFlops : kFloatDivideFlops;

    case HloOpcode::kConvert:
      if (hlo.shape().element_type() == PrimitiveType::BF16 &&
          hlo.operand(0)->shape().element_type() == PrimitiveType::F32) {
        return kF32ToBf16ConvertFlops;
      }
      return 1;

    case HloOpcode::kAbs:
    case HloOpcode::kSign:
      return is_complex ? kComplexAbsFlops : 1;

    case HloOpcode::kMultiply:
      return is_complex ? kComplexMultiplyFlops : 1;

    default:
      return 1;
  }
}

absl::Status CpuHloCostAnalysis::HandleElementwiseOp(
    const HloInstruction* hlo) {
  ABSL_RETURN_IF_ERROR(HloCostAnalysis::HandleElementwiseOp(hlo));

  // The base class routed this either to flops or to transcendentals. Only
  // scale the flops: an op that is already counted as a transcendental is
  // priced by the transcendental rate, which is the expensive rate already.
  const int64_t weight = CpuFlopsPerElement(*hlo);
  if (weight != 1) {
    current_properties_[kFlopsKey] *= weight;
  }
  return absl::OkStatus();
}

absl::Status CpuHloCostAnalysis::HandleCustomCall(
    const HloInstruction* custom_call) {
  ABSL_RETURN_IF_ERROR(HloCostAnalysis::HandleCustomCall(custom_call));

  // The base class writes -1 for a custom call it does not recognise, to mean
  // "unknown". Summing -1 into a fusion's properties is worse than a wrong
  // positive number: it can make a fusion look free, or even beneficial to
  // grow. Replace it with the most defensible thing we can say about an opaque
  // call -- that it at least touches its operands and its output once, and
  // that we have no idea how much arithmetic it does.
  if (current_properties_[kFlopsKey] >= 0 &&
      current_properties_[kBytesAccessedKey] >= 0) {
    return absl::OkStatus();
  }

  int64_t bytes_accessed = GetShapeSize(custom_call->shape());
  current_properties_.set_output_bytes_accessed(
      GetShapeSize(custom_call->shape()));
  for (int i = 0; i < custom_call->operand_count(); ++i) {
    int64_t operand_bytes = GetShapeSize(custom_call->operand(i)->shape());
    bytes_accessed += operand_bytes;
    current_properties_.set_operand_bytes_accessed(i, operand_bytes);
  }
  current_properties_[kBytesAccessedKey] = bytes_accessed;
  current_properties_[kFlopsKey] = 0;
  current_properties_[kOptimalSecondsKey] = 0;
  return absl::OkStatus();
}

std::unique_ptr<HloCostAnalysis>
CpuHloCostAnalysis::CreateNestedCostAnalysis() {
  return std::make_unique<CpuHloCostAnalysis>(options_);
}

}  // namespace xla::cpu
