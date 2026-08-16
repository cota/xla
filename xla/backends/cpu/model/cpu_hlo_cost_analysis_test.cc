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

#include <memory>

#include <gtest/gtest.h>
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/tsl/platform/statusor.h"

namespace xla::cpu {
namespace {

class CpuHloCostAnalysisTest : public HloHardwareIndependentTestBase {
 protected:
  // Runs the analysis over `hlo` and returns it, so tests can query per
  // instruction costs.
  absl::StatusOr<std::unique_ptr<CpuHloCostAnalysis>> Analyze(
      absl::string_view hlo) {
    TF_ASSIGN_OR_RETURN(module_, ParseAndReturnVerifiedModule(hlo));
    HloCostAnalysis::Options options;
    // count_multiple_input_accesses stays false (D15): on CPU a re-read of an
    // already-touched buffer is a cache hit, and the model's bandwidth step
    // function already prices that.
    auto analysis = std::make_unique<CpuHloCostAnalysis>(options);
    TF_RETURN_IF_ERROR(module_->entry_computation()->Accept(analysis.get()));
    return analysis;
  }

  const HloInstruction* Find(absl::string_view name) {
    return module_->entry_computation()->GetInstructionWithName(name);
  }

  std::unique_ptr<VerifiedHloModule> module_;
};

TEST_F(CpuHloCostAnalysisTest, CheapElementwiseOpCostsOneFlopPerElement) {
  TF_ASSERT_OK_AND_ASSIGN(auto analysis, Analyze(R"(
    HloModule m
    ENTRY e {
      p0 = f32[1024] parameter(0)
      p1 = f32[1024] parameter(1)
      ROOT add = f32[1024] add(p0, p1)
    })"));
  EXPECT_EQ(analysis->flop_count(*Find("add")), 1024);
}

TEST_F(CpuHloCostAnalysisTest, FloatDivideIsMoreExpensiveThanMultiply) {
  TF_ASSERT_OK_AND_ASSIGN(auto analysis, Analyze(R"(
    HloModule m
    ENTRY e {
      p0 = f32[1024] parameter(0)
      p1 = f32[1024] parameter(1)
      div = f32[1024] divide(p0, p1)
      mul = f32[1024] multiply(p0, p1)
      ROOT r = f32[1024] add(div, mul)
    })"));
  EXPECT_GT(analysis->flop_count(*Find("div")),
            analysis->flop_count(*Find("mul")));
}

TEST_F(CpuHloCostAnalysisTest, IntegerDivideByConstantIsCheap) {
  TF_ASSERT_OK_AND_ASSIGN(auto analysis, Analyze(R"(
    HloModule m
    ENTRY e {
      p0 = s32[1024] parameter(0)
      p1 = s32[1024] parameter(1)
      c = s32[] constant(7)
      bc = s32[1024] broadcast(c), dimensions={}
      by_const = s32[1024] divide(p0, bc)
      by_param = s32[1024] divide(p0, p1)
      ROOT r = s32[1024] add(by_const, by_param)
    })"));
  EXPECT_EQ(analysis->flop_count(*Find("by_const")), 1024);
  EXPECT_GT(analysis->flop_count(*Find("by_param")),
            analysis->flop_count(*Find("by_const")));
}

TEST_F(CpuHloCostAnalysisTest, F32ToBf16ConvertIsMoreExpensiveThanBf16ToF32) {
  TF_ASSERT_OK_AND_ASSIGN(auto analysis, Analyze(R"(
    HloModule m
    ENTRY e {
      p0 = f32[1024] parameter(0)
      narrow = bf16[1024] convert(p0)
      ROOT widen = f32[1024] convert(narrow)
    })"));
  EXPECT_GT(analysis->flop_count(*Find("narrow")),
            analysis->flop_count(*Find("widen")));
}

TEST_F(CpuHloCostAnalysisTest, TranscendentalsAreNotDoubleCounted) {
  TF_ASSERT_OK_AND_ASSIGN(auto analysis, Analyze(R"(
    HloModule m
    ENTRY e {
      p0 = f32[1024] parameter(0)
      ROOT e0 = f32[1024] exponential(p0)
    })"));
  // exp lands in the transcendental bucket, and must not also be charged
  // flops -- a CPU weight applies only to the flops bucket.
  EXPECT_EQ(analysis->transcendental_count(*Find("e0")), 1024);
  EXPECT_EQ(analysis->flop_count(*Find("e0")), 0);
}

TEST_F(CpuHloCostAnalysisTest, UnknownCustomCallIsNeverNegative) {
  TF_ASSERT_OK_AND_ASSIGN(auto analysis, Analyze(R"(
    HloModule m
    ENTRY e {
      p0 = f32[1024] parameter(0)
      ROOT cc = f32[1024] custom-call(p0), custom_call_target="mystery"
    })"));
  const HloInstruction* cc = Find("cc");
  EXPECT_GE(analysis->flop_count(*cc), 0);
  EXPECT_GE(analysis->bytes_accessed(*cc), 0);
  // It reads its operand and writes its output: 2 * 1024 * 4 bytes.
  EXPECT_EQ(analysis->bytes_accessed(*cc), 2 * 1024 * 4);
}

}  // namespace
}  // namespace xla::cpu
