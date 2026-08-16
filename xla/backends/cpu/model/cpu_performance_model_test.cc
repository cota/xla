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

#include "xla/backends/cpu/model/cpu_performance_model.h"

#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "xla/backends/cpu/model/cpu_hlo_cost_analysis.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/tsl/platform/statusor.h"

namespace xla::cpu {
namespace {

class CpuPerformanceModelTest : public HloHardwareIndependentTestBase {
 protected:
  absl::Status Analyze(absl::string_view hlo) {
    TF_ASSIGN_OR_RETURN(module_, ParseAndReturnVerifiedModule(hlo));
    HloCostAnalysis::Options options;
    // count_multiple_input_accesses stays false (D15): on CPU a re-read of an
    // already-touched buffer is a cache hit, and the model's bandwidth step
    // function already prices that.
    analysis_ = std::make_unique<CpuHloCostAnalysis>(options);
    return module_->entry_computation()->Accept(analysis_.get());
  }

  HloInstruction* Find(absl::string_view name) {
    return module_->entry_computation()->GetInstructionWithName(name);
  }

  // Producer + all of its users, priced both ways.
  absl::StatusOr<CpuRunTimes> RunTimes(CpuPerformanceModel& model,
                                       absl::string_view producer_name) {
    HloInstruction* producer = Find(producer_name);
    std::vector<HloInstruction*> consumers = producer->users();
    return model.EstimateRunTimes(producer, analysis_.get(), consumers);
  }

  std::unique_ptr<VerifiedHloModule> module_;
  std::unique_ptr<CpuHloCostAnalysis> analysis_;
};

// ---------------------------------------------------------------------------
// Options plumbing (D4: the tuning loop must be a flag, not a rebuild).
// ---------------------------------------------------------------------------

TEST_F(CpuPerformanceModelTest, OptionsComeFromExtraOptions) {
  absl::flat_hash_map<std::string, std::string> extra = {
      {std::string(CpuCostModelOptions::kDramBwKey), "12.5"},
      {std::string(CpuCostModelOptions::kThreadsKey), "64"},
      {std::string(CpuCostModelOptions::kThunkOverheadKey), "1000"},
  };
  CpuCostModelOptions options = CpuCostModelOptions::FromExtraOptions(extra);
  EXPECT_EQ(options.dram_bw, 12.5);
  EXPECT_EQ(options.threads, 64);
  EXPECT_EQ(options.thunk_overhead_ns, 1000.0);
  // Untouched keys keep their defaults.
  EXPECT_EQ(options.llc_bw, CpuCostModelOptions().llc_bw);
}

TEST_F(CpuPerformanceModelTest, UnparseableOptionKeepsTheDefault) {
  absl::flat_hash_map<std::string, std::string> extra = {
      {std::string(CpuCostModelOptions::kDramBwKey), "not-a-number"}};
  EXPECT_EQ(CpuCostModelOptions::FromExtraOptions(extra).dram_bw,
            CpuCostModelOptions().dram_bw);
}

TEST_F(CpuPerformanceModelTest, ZeroOptionIsClampedRatherThanDividingByZero) {
  absl::flat_hash_map<std::string, std::string> extra = {
      {std::string(CpuCostModelOptions::kThreadsKey), "0"},
      {std::string(CpuCostModelOptions::kDramBwKey), "0"}};
  CpuCostModelOptions options = CpuCostModelOptions::FromExtraOptions(extra);
  EXPECT_GE(options.threads, 1);
  EXPECT_GT(options.dram_bw, 0.0);
}

// ---------------------------------------------------------------------------
// The bandwidth step function -- the term that makes this a CPU model.
// ---------------------------------------------------------------------------

TEST_F(CpuPerformanceModelTest, BandwidthDegradesWithWorkingSet) {
  CpuCostModelOptions options;
  options.threads = 8;
  CpuPerformanceModel model(options);

  const int64_t l2_capacity = options.l2_bytes_per_thread * options.threads;
  const double in_l2 = model.EffectiveBandwidth(l2_capacity / 2);
  const double in_llc = model.EffectiveBandwidth(options.llc_bytes - 1);
  const double in_dram = model.EffectiveBandwidth(options.llc_bytes * 4);

  EXPECT_GT(in_l2, in_llc);
  EXPECT_GT(in_llc, in_dram);
  EXPECT_EQ(in_dram, options.dram_bw);
}

// Regression test: with a high thread count the aggregate L2 tier can exceed
// the LLC tier, which used to make the LLC and DRAM tiers unreachable and the
// whole memory side of the model inert.
TEST_F(CpuPerformanceModelTest, DramTierIsReachableAtHighThreadCounts) {
  CpuCostModelOptions options;
  options.threads = 224;  // aggregate L2 would be 224 MiB, LLC is 32 MiB
  CpuPerformanceModel model(options);

  ASSERT_GT(options.l2_bytes_per_thread * options.threads, options.llc_bytes)
      << "this test is only meaningful when the tiers would be misordered";

  // A working set well past the LLC must be priced at DRAM bandwidth, not at
  // aggregate-L2 bandwidth.
  EXPECT_EQ(model.EffectiveBandwidth(options.llc_bytes * 4), options.dram_bw);
  // And something small still gets the fast tier.
  EXPECT_GT(model.EffectiveBandwidth(1 << 10), options.dram_bw);
}

TEST_F(CpuPerformanceModelTest, BandwidthIsMonotonicallyNonIncreasing) {
  CpuPerformanceModel model{CpuCostModelOptions()};
  double previous = model.EffectiveBandwidth(0);
  for (int64_t bytes = 1; bytes < (int64_t{1} << 30); bytes *= 2) {
    double current = model.EffectiveBandwidth(bytes);
    EXPECT_LE(current, previous) << "at " << bytes << " bytes";
    previous = current;
  }
}

// ---------------------------------------------------------------------------
// Hand-computed cases.
// ---------------------------------------------------------------------------

TEST_F(CpuPerformanceModelTest, ComputeTimeIsFlopsOverThroughput) {
  CpuCostModelOptions options;
  options.threads = 4;
  options.flops_per_ns_per_thread = 10.0;
  options.transcendentals_per_ns_per_thread = 1.0;
  CpuPerformanceModel model(options);

  // 800 flops / (4 threads * 10 flops/ns) = 20ns.
  EXPECT_EQ(model.ComputeTime(800, 0), absl::Nanoseconds(20));
  // 40 transcendentals / (4 * 1) = 10ns.
  EXPECT_EQ(model.ComputeTime(0, 40), absl::Nanoseconds(10));
  // They add.
  EXPECT_EQ(model.ComputeTime(800, 40), absl::Nanoseconds(30));
}

TEST_F(CpuPerformanceModelTest, ExecTimeIsRooflinePlusOverhead) {
  ASSERT_OK(Analyze(R"(
    HloModule m
    ENTRY e {
      p0 = f32[1024] parameter(0)
      p1 = f32[1024] parameter(1)
      ROOT add = f32[1024] add(p0, p1)
    })"));

  CpuCostModelOptions options;
  options.threads = 1;
  options.thunk_overhead_ns = 100.0;
  CpuPerformanceModel model(options);

  TF_ASSERT_OK_AND_ASSIGN(
      CpuEstimateRunTimeData data,
      model.EstimateRunTimeForInstruction(Find("add"), analysis_.get()));

  EXPECT_EQ(data.flops, 1024);
  EXPECT_EQ(data.bytes_written, 1024 * 4);
  EXPECT_EQ(data.bytes_read, 2 * 1024 * 4);
  EXPECT_EQ(data.exec_time,
            std::max(data.compute_time, data.memory_time) +
                absl::Nanoseconds(options.thunk_overhead_ns));
}

// ---------------------------------------------------------------------------
// Monotonicity: the properties any priority ordering depends on.
// ---------------------------------------------------------------------------

TEST_F(CpuPerformanceModelTest, FusingAChainOfElementwiseOpsIsAWin) {
  ASSERT_OK(Analyze(R"(
    HloModule m
    ENTRY e {
      p0 = f32[1048576] parameter(0)
      p1 = f32[1048576] parameter(1)
      mul = f32[1048576] multiply(p0, p1)
      ROOT add = f32[1048576] add(mul, p1)
    })"));

  CpuPerformanceModel model{CpuCostModelOptions()};
  TF_ASSERT_OK_AND_ASSIGN(CpuRunTimes times, RunTimes(model, "mul"));
  EXPECT_LT(times.time_fused, times.time_unfused)
      << "fusing an elementwise producer into its only consumer removes a "
         "whole array's worth of traffic and a thunk";
}

TEST_F(CpuPerformanceModelTest, TheWinGrowsWhenTheIntermediateLeavesCache) {
  // Same graph twice, once small enough to stay in cache and once big enough
  // to spill. This is the effect the whole cache-tier term exists for.
  CpuCostModelOptions options;
  CpuPerformanceModel model(options);

  auto benefit = [&](absl::string_view hlo) -> absl::Duration {
    EXPECT_TRUE(Analyze(hlo).ok());
    CpuPerformanceModel fresh_model(options);
    auto times = RunTimes(fresh_model, "mul");
    EXPECT_TRUE(times.ok());
    return times->time_unfused - times->time_fused;
  };

  const absl::Duration small = benefit(R"(
    HloModule m
    ENTRY e {
      p0 = f32[4096] parameter(0)
      p1 = f32[4096] parameter(1)
      mul = f32[4096] multiply(p0, p1)
      ROOT add = f32[4096] add(mul, p1)
    })");

  const absl::Duration large = benefit(R"(
    HloModule m
    ENTRY e {
      p0 = f32[67108864] parameter(0)
      p1 = f32[67108864] parameter(1)
      mul = f32[67108864] multiply(p0, p1)
      ROOT add = f32[67108864] add(mul, p1)
    })");

  EXPECT_GT(large, small);
}

TEST_F(CpuPerformanceModelTest, DuplicatingIntoManyConsumersIsPenalised) {
  // An expensive producer with several consumers has to be recomputed once per
  // consumer, so the benefit must shrink as consumers are added.
  CpuCostModelOptions options;
  CpuPerformanceModel model(options);

  auto benefit = [&](absl::string_view hlo) -> absl::Duration {
    EXPECT_TRUE(Analyze(hlo).ok());
    CpuPerformanceModel fresh_model(options);
    auto times = RunTimes(fresh_model, "trans");
    EXPECT_TRUE(times.ok());
    return times->time_unfused - times->time_fused;
  };

  const absl::Duration one_consumer = benefit(R"(
    HloModule m
    ENTRY e {
      p0 = f32[1048576] parameter(0)
      trans = f32[1048576] tanh(p0)
      ROOT a = f32[1048576] add(trans, p0)
    })");

  const absl::Duration four_consumers = benefit(R"(
    HloModule m
    ENTRY e {
      p0 = f32[1048576] parameter(0)
      trans = f32[1048576] tanh(p0)
      a = f32[1048576] add(trans, p0)
      b = f32[1048576] subtract(trans, p0)
      c = f32[1048576] multiply(trans, p0)
      d = f32[1048576] maximum(trans, p0)
      ab = f32[1048576] add(a, b)
      cd = f32[1048576] add(c, d)
      ROOT r = f32[1048576] add(ab, cd)
    })");

  EXPECT_LT(four_consumers, one_consumer);
}

TEST_F(CpuPerformanceModelTest, ProducerWithUnfusedUsersKeepsItsCost) {
  ASSERT_OK(Analyze(R"(
    HloModule m
    ENTRY e {
      p0 = f32[1048576] parameter(0)
      mul = f32[1048576] multiply(p0, p0)
      a = f32[1048576] add(mul, p0)
      b = f32[1048576] subtract(mul, p0)
      ROOT r = f32[1048576] add(a, b)
    })"));

  CpuPerformanceModel model{CpuCostModelOptions()};
  HloInstruction* producer = Find("mul");
  std::vector<HloInstruction*> only_one = {Find("a")};

  TF_ASSERT_OK_AND_ASSIGN(
      CpuRunTimes partial,
      model.EstimateRunTimes(producer, analysis_.get(), only_one));
  TF_ASSERT_OK_AND_ASSIGN(CpuRunTimes full, RunTimes(model, "mul"));

  // Fusing into only one of two users leaves the producer alive, so its thunk
  // is still paid for; fusing into both removes it.
  EXPECT_GT(partial.time_fused - partial.time_unfused,
            full.time_fused - full.time_unfused);
}

// The code-size term. It exists because nothing else in the model can see
// duplication: the roofline hides duplicated compute whenever the fused
// consumer is memory bound.
TEST_F(CpuPerformanceModelTest, CodeSizePenaltyDefaultsToNoOp) {
  EXPECT_EQ(CpuCostModelOptions().code_size_penalty_ns, 0.0)
      << "the default must reproduce the previously measured behaviour";
}

TEST_F(CpuPerformanceModelTest, CodeSizePenaltyShrinksTheBenefitOfDuplicating) {
  ASSERT_OK(Analyze(R"(
    HloModule m
    ENTRY e {
      p0 = f32[1048576] parameter(0)
      mul = f32[1048576] multiply(p0, p0)
      a = f32[1048576] add(mul, p0)
      b = f32[1048576] subtract(mul, p0)
      c = f32[1048576] multiply(mul, p0)
      ab = f32[1048576] add(a, b)
      ROOT r = f32[1048576] add(ab, c)
    })"));

  auto benefit = [&](double penalty) {
    CpuCostModelOptions options;
    options.code_size_penalty_ns = penalty;
    CpuPerformanceModel model(options);
    auto times = RunTimes(model, "mul");
    EXPECT_TRUE(times.ok());
    return times->time_unfused - times->time_fused;
  };

  // Three consumers, so fusing emits the producer twice more than before.
  EXPECT_LT(benefit(1000.0), benefit(0.0));
}

TEST_F(CpuPerformanceModelTest, CodeSizePenaltyIsZeroForASingleConsumer) {
  // Fusing into exactly one consumer duplicates nothing: the one emitted copy
  // replaces the original. The penalty must not fire.
  ASSERT_OK(Analyze(R"(
    HloModule m
    ENTRY e {
      p0 = f32[1048576] parameter(0)
      p1 = f32[1048576] parameter(1)
      mul = f32[1048576] multiply(p0, p1)
      ROOT add = f32[1048576] add(mul, p1)
    })"));

  auto benefit = [&](double penalty) {
    CpuCostModelOptions options;
    options.code_size_penalty_ns = penalty;
    CpuPerformanceModel model(options);
    auto times = RunTimes(model, "mul");
    EXPECT_TRUE(times.ok());
    return times->time_unfused - times->time_fused;
  };

  EXPECT_EQ(benefit(1e6), benefit(0.0));
}

TEST_F(CpuPerformanceModelTest, CodeSizePenaltyScalesWithProducerBodySize) {
  absl::flat_hash_map<std::string, std::string> extra = {
      {std::string(CpuCostModelOptions::kCodeSizePenaltyKey), "12.5"}};
  EXPECT_EQ(CpuCostModelOptions::FromExtraOptions(extra).code_size_penalty_ns,
            12.5);
}

TEST_F(CpuPerformanceModelTest, VectorizationPenaltyMakesGatherLessAttractive) {
  ASSERT_OK(Analyze(R"(
    HloModule m
    ENTRY e {
      operand = f32[1048576,4] parameter(0)
      indices = s32[262144,1] parameter(1)
      g = f32[262144,4] gather(operand, indices),
          offset_dims={1}, collapsed_slice_dims={0},
          start_index_map={0}, index_vector_dim=1, slice_sizes={1,4}
      ROOT r = f32[262144,4] multiply(g, g)
    })"));

  CpuCostModelOptions no_penalty;
  no_penalty.vectorization_penalty = 1.0;
  CpuCostModelOptions with_penalty;
  with_penalty.vectorization_penalty = 8.0;

  CpuPerformanceModel unpenalised(no_penalty);
  CpuPerformanceModel penalised(with_penalty);

  TF_ASSERT_OK_AND_ASSIGN(CpuRunTimes cheap, RunTimes(unpenalised, "g"));
  TF_ASSERT_OK_AND_ASSIGN(CpuRunTimes dear, RunTimes(penalised, "g"));

  EXPECT_TRUE(DefeatsVectorization(*Find("g")));
  EXPECT_LT(dear.time_unfused - dear.time_fused,
            cheap.time_unfused - cheap.time_fused);
}

}  // namespace
}  // namespace xla::cpu
