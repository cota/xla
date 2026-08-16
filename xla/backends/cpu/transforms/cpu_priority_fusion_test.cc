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

#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include "absl/strings/string_view.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/tsl/platform/statusor.h"

namespace xla::cpu {
namespace {

class CpuPriorityFusionTest : public HloHardwareIndependentTestBase {
 protected:
  absl::StatusOr<bool> Run(absl::string_view hlo, bool may_duplicate = true) {
    TF_ASSIGN_OR_RETURN(module_, ParseAndReturnVerifiedModule(hlo));
    CpuPriorityFusion pass(&alias_info_, may_duplicate);
    return pass.Run(module_.get());
  }

  const HloInstruction* Root() const {
    return module_->entry_computation()->root_instruction();
  }

  // Every instruction of the given opcode anywhere in the module, including
  // inside fusion computations.
  int CountOpcode(HloOpcode opcode) const {
    int count = 0;
    for (const HloComputation* computation : module_->computations()) {
      for (const HloInstruction* instr : computation->instructions()) {
        count += instr->opcode() == opcode;
      }
    }
    return count;
  }

  int CountFusions() const {
    int count = 0;
    for (const HloComputation* computation : module_->computations()) {
      for (const HloInstruction* instr : computation->instructions()) {
        count += instr->opcode() == HloOpcode::kFusion;
      }
    }
    return count;
  }

  AliasInfo alias_info_;
  std::unique_ptr<VerifiedHloModule> module_;
};

// ---------------------------------------------------------------------------
// The pass does something at all.
// ---------------------------------------------------------------------------

TEST_F(CpuPriorityFusionTest, FusesAnElementwiseChain) {
  TF_ASSERT_OK_AND_ASSIGN(bool changed, Run(R"(
    HloModule m
    ENTRY e {
      p0 = f32[1048576] parameter(0)
      p1 = f32[1048576] parameter(1)
      mul = f32[1048576] multiply(p0, p1)
      neg = f32[1048576] negate(mul)
      ROOT add = f32[1048576] add(neg, p1)
    })"));
  EXPECT_TRUE(changed);
  EXPECT_EQ(Root()->opcode(), HloOpcode::kFusion);
  EXPECT_EQ(CountFusions(), 1);
}

TEST_F(CpuPriorityFusionTest, LeavesAGraphWithNothingToFuseAlone) {
  TF_ASSERT_OK_AND_ASSIGN(bool changed, Run(R"(
    HloModule m
    ENTRY e {
      p0 = f32[4,4] parameter(0)
      p1 = f32[4,4] parameter(1)
      ROOT d = f32[4,4] dot(p0, p1),
          lhs_contracting_dims={1}, rhs_contracting_dims={0}
    })"));
  EXPECT_FALSE(changed);
}

// ---------------------------------------------------------------------------
// *** CORRECTNESS ***
// ---------------------------------------------------------------------------

TEST_F(CpuPriorityFusionTest, DoesNotDuplicateAStableSoftmaxShiftProducer) {
  // `scaled` feeds both the row-max reduce and the exp-shift subtract.
  // Duplicating it lets FMA contraction produce a recomputed copy that differs
  // from the one the max was taken over, and exp() turns that into inf/nan.
  // The cost model must not be able to overrule this.
  TF_ASSERT_OK_AND_ASSIGN(bool changed, Run(R"(
    HloModule m
    max_reducer {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT m = f32[] maximum(a, b)
    }
    ENTRY e {
      logits = f32[128,1024] parameter(0)
      scale = f32[128,1024] parameter(1)
      scaled = f32[128,1024] multiply(logits, scale)
      neg_inf = f32[] constant(-inf)
      rowmax = f32[128] reduce(scaled, neg_inf), dimensions={1},
          to_apply=max_reducer
      bcast = f32[128,1024] broadcast(rowmax), dimensions={0}
      shifted = f32[128,1024] subtract(scaled, bcast)
      ROOT ex = f32[128,1024] exponential(shifted)
    })"));
  (void)changed;

  // `scaled` must still exist exactly once, at the top level, not copied into
  // a fusion or duplicated across two.
  int multiplies = CountOpcode(HloOpcode::kMultiply);
  EXPECT_EQ(multiplies, 1)
      << "the coupled reduce/exp-shift producer was duplicated";
  const HloInstruction* scaled =
      module_->entry_computation()->GetInstructionWithName("scaled");
  ASSERT_NE(scaled, nullptr)
      << "the coupled producer was fused away instead of being materialized";
}

// ---------------------------------------------------------------------------
// Ported vetoes.
// ---------------------------------------------------------------------------

TEST_F(CpuPriorityFusionTest, DoesNotFuseWideConcatenate) {
  TF_ASSERT_OK_AND_ASSIGN(bool changed, Run(R"(
    HloModule m
    ENTRY e {
      p0 = f32[128] parameter(0)
      c = f32[1152] concatenate(p0, p0, p0, p0, p0, p0, p0, p0, p0),
          dimensions={0}
      ROOT n = f32[1152] negate(c)
    })"));
  EXPECT_FALSE(changed) << "a 9-operand concatenate must not be fused";
}

TEST_F(CpuPriorityFusionTest, DoesNotFuseMinorDimensionConcatenate) {
  TF_ASSERT_OK_AND_ASSIGN(bool changed, Run(R"(
    HloModule m
    ENTRY e {
      p0 = f32[64,128] parameter(0)
      c = f32[64,256] concatenate(p0, p0), dimensions={1}
      ROOT n = f32[64,256] negate(c)
    })"));
  EXPECT_FALSE(changed)
      << "concatenating on the minor dimension with dim >= 128 must not fuse";
}

TEST_F(CpuPriorityFusionTest, FusesMinorDimensionConcatenateWhenItIsSmall) {
  TF_ASSERT_OK_AND_ASSIGN(bool changed, Run(R"(
    HloModule m
    ENTRY e {
      p0 = f32[64,8] parameter(0)
      c = f32[64,16] concatenate(p0, p0), dimensions={1}
      ROOT n = f32[64,16] negate(c)
    })"));
  EXPECT_TRUE(changed)
      << "a small minor-dimension concatenate has no vectorization to lose";
}

TEST_F(CpuPriorityFusionTest, DoesNotFuseNonScalarConstants) {
  TF_ASSERT_OK_AND_ASSIGN(bool changed, Run(R"(
    HloModule m
    ENTRY e {
      c = f32[1024] constant({...})
      p0 = f32[1024] parameter(0)
      ROOT a = f32[1024] add(c, p0)
    })"));
  EXPECT_FALSE(changed);
}

TEST_F(CpuPriorityFusionTest, DoesNotFuseIntoAGeneralDot) {
  TF_ASSERT_OK_AND_ASSIGN(bool changed, Run(R"(
    HloModule m
    ENTRY e {
      p0 = f32[512,512] parameter(0)
      p1 = f32[512,512] parameter(1)
      n = f32[512,512] negate(p0)
      ROOT d = f32[512,512] dot(n, p1),
          lhs_contracting_dims={1}, rhs_contracting_dims={0}
    })"));
  EXPECT_FALSE(changed)
      << "a general dot goes to a GEMM kernel, which precludes fusion";
}

TEST_F(CpuPriorityFusionTest, FusesIntoASmallMatrixVectorDot) {
  TF_ASSERT_OK_AND_ASSIGN(bool changed, Run(R"(
    HloModule m
    ENTRY e {
      lhs = f32[256] parameter(0)
      p1 = f32[256,64] parameter(1)
      n = f32[256,64] negate(p1)
      ROOT d = f32[64] dot(lhs, n),
          lhs_contracting_dims={0}, rhs_contracting_dims={0}
    })"));
  EXPECT_TRUE(changed)
      << "a 1 KiB vector operand is under the 16 KiB threshold, so an "
         "elemental dot beats calling out to a GEMM kernel";
}

TEST_F(CpuPriorityFusionTest, ChoosesOutputFusionKindForDotPlusAdd) {
  TF_ASSERT_OK_AND_ASSIGN(bool changed, Run(R"(
    HloModule m
    ENTRY e {
      lhs = f32[256] parameter(0)
      rhs = f32[256,64] parameter(1)
      bias = f32[64] parameter(2)
      d = f32[64] dot(lhs, rhs),
          lhs_contracting_dims={0}, rhs_contracting_dims={0}
      ROOT a = f32[64] add(d, bias)
    })"));
  ASSERT_TRUE(changed);
  ASSERT_EQ(Root()->opcode(), HloOpcode::kFusion);
  EXPECT_EQ(Root()->fusion_kind(), HloInstruction::FusionKind::kOutput)
      << "dot+add is CPU's one output fusion and must keep that kind";
}

TEST_F(CpuPriorityFusionTest, DoesNotDuplicateWhenDuplicationIsDisabled) {
  // With multi-output fusion enabled the CPU pipeline wants an un-duplicated
  // graph, so a producer with two users must stay put.
  TF_ASSERT_OK_AND_ASSIGN(bool changed, Run(R"(
    HloModule m
    ENTRY e {
      p0 = f32[1048576] parameter(0)
      mul = f32[1048576] multiply(p0, p0)
      a = f32[1048576] add(mul, p0)
      b = f32[1048576] subtract(mul, p0)
      ROOT r = f32[1048576] add(a, b)
    })",
                                            /*may_duplicate=*/false));
  (void)changed;
  EXPECT_EQ(CountOpcode(HloOpcode::kMultiply), 1);
}

TEST_F(CpuPriorityFusionTest, DoesNotFuseInsideACustomFusion) {
  TF_ASSERT_OK_AND_ASSIGN(bool changed, Run(R"(
    HloModule m
    custom_computation {
      p0 = f32[1024] parameter(0)
      n = f32[1024] negate(p0)
      ROOT a = f32[1024] add(n, n)
    }
    ENTRY e {
      p0 = f32[1024] parameter(0)
      ROOT f = f32[1024] fusion(p0), kind=kCustom, calls=custom_computation
    })"));
  EXPECT_FALSE(changed)
      << "instructions inside a custom fusion are off limits";
}

// ---------------------------------------------------------------------------
// The pass leaves a valid module behind.
// ---------------------------------------------------------------------------

TEST_F(CpuPriorityFusionTest, FusesAReductionEpilogue) {
  TF_ASSERT_OK_AND_ASSIGN(bool changed, Run(R"(
    HloModule m
    add_reducer {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT s = f32[] add(a, b)
    }
    ENTRY e {
      p0 = f32[1024,1024] parameter(0)
      z = f32[] constant(0)
      n = f32[1024,1024] negate(p0)
      ROOT r = f32[1024] reduce(n, z), dimensions={1}, to_apply=add_reducer
    })"));
  EXPECT_TRUE(changed);
  EXPECT_EQ(Root()->opcode(), HloOpcode::kFusion);
}

// Regression test for the first bug P5-a found. CpuInstructionFusion refuses a
// producer that is already a fusion, which is nearly free there because it
// walks the post-order in reverse and absorbs producers while they are still
// plain instructions. Priority order is different: producers routinely become
// fusions first. Porting that veto verbatim turned this graph into four
// separate kernels, each materializing a full 4 MB intermediate.
TEST_F(CpuPriorityFusionTest, MergesProducerFusionsIntoOneKernel) {
  TF_ASSERT_OK_AND_ASSIGN(bool changed, Run(R"(
    HloModule m
    ENTRY e {
      param_1 = bf16[128,32,256]{2,1,0} parameter(1)
      convert = f32[128,32,256]{2,1,0} convert(param_1)
      bitcast_1 = f32[128,1,32,32,8]{4,3,2,0,1} reshape(convert)
      copy_1 = f32[128,1,32,32,8]{4,3,2,1,0} copy(bitcast_1)
      transpose = f32[128,1,8,32,32]{2,3,4,1,0} transpose(copy_1),
          dimensions={0,1,4,3,2}
      copy_2 = f32[128,1,8,32,32]{4,3,2,1,0} copy(transpose)
      param_0 = f32[128,1,8,32]{3,2,1,0} parameter(0)
      bitcast_2 = f32[128,8,32]{2,1,0} reshape(param_0)
      bcast = f32[128,1,8,32,32]{4,3,2,1,0} broadcast(bitcast_2),
          dimensions={0,2,3}
      sub = f32[128,1,8,32,32]{4,3,2,1,0} subtract(copy_2, bcast)
      ROOT ex = f32[128,1,8,32,32]{4,3,2,1,0} exponential(sub)
    })"));
  ASSERT_TRUE(changed);
  EXPECT_EQ(CountFusions(), 1)
      << "the whole chain must end up in a single loop fusion, not a chain of "
         "kernels each writing out a full intermediate";
  EXPECT_EQ(Root()->opcode(), HloOpcode::kFusion);
}

// Regression test for the second bug P5-a found. A FusionNodeIndexingEvaluation
// cached across fusion steps goes stale as soon as the fusion absorbs anything,
// and asking a stale one about an operand it has never seen throws out of
// indexing_users_.at(). This graph fuses repeatedly into the same consumer,
// which is what triggered it.
TEST_F(CpuPriorityFusionTest, RepeatedFusionIntoOneConsumerDoesNotCrash) {
  TF_ASSERT_OK_AND_ASSIGN(bool changed, Run(R"(
    HloModule m
    ENTRY e {
      p0 = f32[256,256] parameter(0)
      p1 = f32[256,256] parameter(1)
      t = f32[256,256] transpose(p0), dimensions={1,0}
      a = f32[256,256] add(t, p1)
      b = f32[256,256] multiply(a, p1)
      c = f32[256,256] subtract(b, t)
      d = f32[256,256] maximum(c, a)
      ROOT r = f32[256,256] negate(d)
    })"));
  EXPECT_TRUE(changed);
}

TEST_F(CpuPriorityFusionTest, IsIdempotent) {
  constexpr absl::string_view kHlo = R"(
    HloModule m
    ENTRY e {
      p0 = f32[1048576] parameter(0)
      p1 = f32[1048576] parameter(1)
      mul = f32[1048576] multiply(p0, p1)
      ROOT add = f32[1048576] add(mul, p1)
    })";
  TF_ASSERT_OK_AND_ASSIGN(bool changed, Run(kHlo));
  ASSERT_TRUE(changed);

  CpuPriorityFusion second_pass(&alias_info_, /*may_duplicate=*/true);
  TF_ASSERT_OK_AND_ASSIGN(bool changed_again, second_pass.Run(module_.get()));
  EXPECT_FALSE(changed_again)
      << "running the pass twice must not keep rewriting";
}

}  // namespace
}  // namespace xla::cpu
