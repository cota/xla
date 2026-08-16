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

#ifndef XLA_BACKENDS_CPU_MODEL_CPU_PERFORMANCE_MODEL_H_
#define XLA_BACKENDS_CPU_MODEL_CPU_PERFORMANCE_MODEL_H_

#include <cstdint>
#include <string>

#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/service/hlo_module_config.h"

namespace xla::cpu {

// Every constant of the CPU cost model, in one place, so that the tuning loop
// is a benchmark run rather than a rebuild. Each field is settable at runtime
// through XLA_FLAGS=--xla_backend_extra_options=<key>=<value>, with the keys
// named below. There are no magic numbers inside the model itself.
//
// The defaults describe a mainstream server core: AVX2-class vector units, a
// 1 MiB private L2, a 32 MiB shared last level cache, and enough memory
// channels for ~20 GB/s of usable DRAM bandwidth per socket-share. They are
// plausible starting points, not measurements -- see the project plan's D3.
struct CpuCostModelOptions {
  // Keys accepted in xla_backend_extra_options.
  static constexpr absl::string_view kThreadsKey = "xla_cpu_pf_threads";
  static constexpr absl::string_view kFlopsPerNsKey = "xla_cpu_pf_flops_per_ns";
  static constexpr absl::string_view kTranscendentalsPerNsKey =
      "xla_cpu_pf_transcendentals_per_ns";
  static constexpr absl::string_view kL2BytesKey = "xla_cpu_pf_l2_bytes";
  static constexpr absl::string_view kLlcBytesKey = "xla_cpu_pf_llc_bytes";
  static constexpr absl::string_view kL2BwKey = "xla_cpu_pf_l2_bw";
  static constexpr absl::string_view kLlcBwKey = "xla_cpu_pf_llc_bw";
  static constexpr absl::string_view kDramBwKey = "xla_cpu_pf_dram_bw";
  static constexpr absl::string_view kThunkOverheadKey =
      "xla_cpu_pf_thunk_overhead_ns";
  static constexpr absl::string_view kVectorPenaltyKey =
      "xla_cpu_pf_vector_penalty";
  static constexpr absl::string_view kMaxCodeDuplicationKey =
      "xla_cpu_pf_max_code_duplication";
  static constexpr absl::string_view kCodeSizePenaltyKey =
      "xla_cpu_pf_code_size_penalty_ns";

  // How many threads an op is expected to run across. Fusion changes the size
  // of the parallelisable unit, so this scales the compute and cache terms.
  int64_t threads = 8;

  // Sustained elementwise throughput of one thread, in flops per nanosecond.
  // Physically this is vector_lanes * flops_per_lane * issue_width * GHz; the
  // default is a deliberately conservative fraction of an AVX2 core's peak,
  // because fusion loops rarely reach peak.
  double flops_per_ns_per_thread = 16.0;

  // Transcendentals (exp, log, tanh, ...) per nanosecond per thread. These go
  // through a polynomial approximation, so they are roughly an order of
  // magnitude slower than a plain flop.
  double transcendentals_per_ns_per_thread = 2.0;

  // Cache capacities in bytes. L2 is per thread; the last level cache is
  // shared across all of them.
  int64_t l2_bytes_per_thread = 1 << 20;
  int64_t llc_bytes = int64_t{32} << 20;

  // Bandwidths in bytes per nanosecond (== GB/s). L2 is per thread and scales
  // with the thread count; the other two are aggregate figures that already
  // account for every thread contending for the same resource.
  double l2_bw_per_thread = 64.0;
  double llc_bw = 200.0;
  double dram_bw = 20.0;

  // Cost of dispatching one thunk, including spinning up the parallel loop.
  // Much smaller than a GPU kernel launch (which XLA:GPU models at 1us), but
  // not free, and it is what makes fusing tiny ops worthwhile.
  double thunk_overhead_ns = 300.0;

  // Multiplier applied to a fusion's compute time when it contains an op that
  // defeats the vectoriser (gather, dynamic-slice, minor-dimension
  // concatenate). Fusing such an op into a loop can turn a vectorised loop
  // into a scalar one.
  double vectorization_penalty = 2.0;

  // How many times one producer instruction may be emitted inside a single
  // fusion before the fusion is refused. This is a code-size / compile-time
  // limit, not a runtime one, and it is the only knob that acts directly on
  // duplication -- the roofline hides duplicated compute whenever the fused
  // consumer is memory bound, so max(compute, memory) cannot express it.
  // The default matches FusionNodeIndexingEvaluation's own built-in limit, so
  // leaving it alone changes nothing; only smaller values bite.
  int64_t max_code_duplication = 15;

  // Equivalent runtime cost, in nanoseconds, charged per instruction that a
  // fusion DUPLICATES. Fusing a producer into N consumers emits the producer's
  // body N times instead of once, and the measured consequence is compile
  // time: on the worst benchmark the pass produced 2.16x the instructions for
  // 2.5% fewer kernels, and compile time tracked the instruction count almost
  // exactly.
  //
  // Nothing else in the model can express this. The roofline hides duplicated
  // compute whenever the fused consumer is memory bound, and a per-fusion
  // emission limit (max_code_duplication) only sees duplication WITHIN one
  // fusion, not the same producer copied into many separate ones -- which is
  // where most of the growth actually comes from.
  //
  // This is a regularizer, not a physical time: it converts code size into the
  // same units as the benefit so the two can be traded off. DEFAULTS TO ZERO,
  // so leaving it alone reproduces the measured behaviour exactly; raising it
  // buys compile time back at the cost of execution time.
  double code_size_penalty_ns = 0.0;

  // Reads the defaults, then applies any overrides found in
  // config.debug_options().xla_backend_extra_options(). Unparseable values are
  // ignored and leave the default in place.
  static CpuCostModelOptions FromModuleConfig(const HloModuleConfig& config);

  // Same, from a raw key/value map. Exposed for testing.
  static CpuCostModelOptions FromExtraOptions(
      const absl::flat_hash_map<std::string, std::string>& extra_options);

  std::string ToString() const;
};

// What the model believes about running one instruction (or one fusion) on its
// own, as its own thunk.
struct CpuEstimateRunTimeData {
  absl::Duration exec_time;
  int64_t flops = 0;
  int64_t transcendentals = 0;
  int64_t bytes_read = 0;
  int64_t bytes_written = 0;

  // The compute and memory halves of exec_time, before the max() and before
  // the thunk overhead. Kept so that a regression can be attributed to a term
  // rather than to "the cost model".
  absl::Duration compute_time;
  absl::Duration memory_time;
};

// The two numbers a priority is made of.
struct CpuRunTimes {
  absl::Duration time_unfused;
  absl::Duration time_fused;
};

// The CPU analogue of CombinedGpuPerformanceModel.
//
// The model is a roofline per thunk, plus a bandwidth that depends on the
// working set:
//
//   exec_time    = max(compute_time, memory_time) + thunk_overhead
//   compute_time = flops / (threads * flops_per_ns)
//                  + transcendentals / (threads * transcendentals_per_ns)
//   memory_time  = bytes / effective_bandwidth(working_set)
//
// effective_bandwidth is a step function over the cache hierarchy, and it is
// the term that makes this a CPU model rather than a rescaled GPU one: fusing
// away an intermediate that already fits in L2 buys almost nothing, while
// fusing away one that spills to DRAM buys a lot.
//
// Fusing a producer into all of its consumers then trades
//   - one whole thunk (its overhead, and the write of its output), plus every
//     consumer's read of that output, against
//   - recomputing the producer's arithmetic once per consumer, and every
//     consumer now reading the producer's inputs instead.
class CpuPerformanceModel {
 public:
  explicit CpuPerformanceModel(CpuCostModelOptions options)
      : options_(options) {}

  const CpuCostModelOptions& options() const { return options_; }

  // Cost of running `instr` as its own thunk. Cached.
  absl::StatusOr<CpuEstimateRunTimeData> EstimateRunTimeForInstruction(
      const HloInstruction* instr, const HloCostAnalysis* cost_analysis);

  // time_unfused: `producer` and every consumer as separate thunks.
  // time_fused:   `producer` fused into every consumer.
  absl::StatusOr<CpuRunTimes> EstimateRunTimes(
      const HloInstruction* producer, const HloCostAnalysis* cost_analysis,
      absl::Span<HloInstruction* const> fused_consumers);

  // Drops the cached estimate for `instr`. Must be called whenever `instr` is
  // modified.
  void Invalidate(const HloInstruction& instr) { cache_.erase(&instr); }

  // Bytes per nanosecond available to a thunk whose working set is
  // `working_set_bytes`. Exposed because it is the single most important term
  // in the model and therefore the thing tests pin down.
  double EffectiveBandwidth(int64_t working_set_bytes) const;

  // Time to execute `flops` flops and `transcendentals` transcendentals.
  absl::Duration ComputeTime(int64_t flops, int64_t transcendentals) const;

 private:
  CpuCostModelOptions options_;
  absl::flat_hash_map<const HloInstruction*, CpuEstimateRunTimeData> cache_;
};

// True if fusing `instr` into an elementwise loop risks defeating the
// vectoriser, so that the fused compute time should be penalised.
bool DefeatsVectorization(const HloInstruction& instr);

}  // namespace xla::cpu

#endif  // XLA_BACKENDS_CPU_MODEL_CPU_PERFORMANCE_MODEL_H_
