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

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>

#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape.h"
#include "xla/shape_util.h"

namespace xla::cpu {
namespace {

// Looks `key` up with `lookup` and, if it is present and parses, overwrites
// `*out`. An unparseable value leaves the default alone: a typo in an
// XLA_FLAGS sweep should not silently zero a bandwidth.
void SetIfPresent(
    const std::function<const std::string*(absl::string_view)>& lookup,
    absl::string_view key, double* out) {
  const std::string* value = lookup(key);
  double parsed;
  if (value != nullptr && absl::SimpleAtod(*value, &parsed)) {
    *out = parsed;
  }
}

void SetIfPresent(
    const std::function<const std::string*(absl::string_view)>& lookup,
    absl::string_view key, int64_t* out) {
  const std::string* value = lookup(key);
  int64_t parsed;
  if (value != nullptr && absl::SimpleAtoi(*value, &parsed)) {
    *out = parsed;
  }
}

CpuCostModelOptions ApplyOverrides(
    CpuCostModelOptions options,
    const std::function<const std::string*(absl::string_view)>& lookup) {
  SetIfPresent(lookup, CpuCostModelOptions::kThreadsKey, &options.threads);
  SetIfPresent(lookup, CpuCostModelOptions::kFlopsPerNsKey,
               &options.flops_per_ns_per_thread);
  SetIfPresent(lookup, CpuCostModelOptions::kTranscendentalsPerNsKey,
               &options.transcendentals_per_ns_per_thread);
  SetIfPresent(lookup, CpuCostModelOptions::kL2BytesKey,
               &options.l2_bytes_per_thread);
  SetIfPresent(lookup, CpuCostModelOptions::kLlcBytesKey, &options.llc_bytes);
  SetIfPresent(lookup, CpuCostModelOptions::kL2BwKey,
               &options.l2_bw_per_thread);
  SetIfPresent(lookup, CpuCostModelOptions::kLlcBwKey, &options.llc_bw);
  SetIfPresent(lookup, CpuCostModelOptions::kDramBwKey, &options.dram_bw);
  SetIfPresent(lookup, CpuCostModelOptions::kThunkOverheadKey,
               &options.thunk_overhead_ns);
  SetIfPresent(lookup, CpuCostModelOptions::kVectorPenaltyKey,
               &options.vectorization_penalty);
  SetIfPresent(lookup, CpuCostModelOptions::kMaxCodeDuplicationKey,
               &options.max_code_duplication);
  SetIfPresent(lookup, CpuCostModelOptions::kCodeSizePenaltyKey,
               &options.code_size_penalty_ns);

  // Clamp the values a benchmark sweep could otherwise use to divide by zero.
  options.threads = std::max<int64_t>(options.threads, 1);
  options.flops_per_ns_per_thread =
      std::max(options.flops_per_ns_per_thread, 1e-6);
  options.transcendentals_per_ns_per_thread =
      std::max(options.transcendentals_per_ns_per_thread, 1e-6);
  options.l2_bw_per_thread = std::max(options.l2_bw_per_thread, 1e-6);
  options.llc_bw = std::max(options.llc_bw, 1e-6);
  options.dram_bw = std::max(options.dram_bw, 1e-6);
  options.max_code_duplication = std::max<int64_t>(options.max_code_duplication, 1);
  options.code_size_penalty_ns = std::max(options.code_size_penalty_ns, 0.0);
  return options;
}

// Bytes the instruction writes, and bytes it reads.
int64_t BytesWritten(const HloCostAnalysis& cost_analysis,
                     const HloInstruction& instr) {
  return cost_analysis.output_bytes_accessed(instr);
}

int64_t BytesRead(const HloCostAnalysis& cost_analysis,
                  const HloInstruction& instr) {
  return std::max<int64_t>(cost_analysis.bytes_accessed(instr) -
                               cost_analysis.output_bytes_accessed(instr),
                           0);
}

// Bytes `consumer` reads from `producer`, summed over every operand slot the
// producer occupies.
int64_t BytesReadFrom(const HloCostAnalysis& cost_analysis,
                      const HloInstruction& consumer,
                      const HloInstruction& producer) {
  int64_t bytes = 0;
  for (int64_t i = 0; i < consumer.operand_count(); ++i) {
    if (consumer.operand(i) == &producer) {
      bytes += cost_analysis.operand_bytes_accessed(consumer, i);
    }
  }
  return bytes;
}

// How many instructions a fusion has to emit for this producer. A fusion
// producer contributes its whole body; anything else is one instruction.
int64_t EmittedInstructionCount(const HloInstruction& producer) {
  return producer.opcode() == HloOpcode::kFusion
             ? producer.fused_instruction_count()
             : 1;
}

bool ConcatenatesMinorDimension(const HloInstruction& instr) {
  const Shape& shape = instr.shape();
  if (!shape.IsArray() || !shape.has_layout() || shape.dimensions().empty()) {
    return false;
  }
  return instr.concatenate_dimension() == shape.layout().minor_to_major(0);
}

}  // namespace

CpuCostModelOptions CpuCostModelOptions::FromExtraOptions(
    const absl::flat_hash_map<std::string, std::string>& extra_options) {
  return ApplyOverrides(
      CpuCostModelOptions(),
      [&extra_options](absl::string_view key) -> const std::string* {
        auto it = extra_options.find(key);
        return it == extra_options.end() ? nullptr : &it->second;
      });
}

CpuCostModelOptions CpuCostModelOptions::FromModuleConfig(
    const HloModuleConfig& config) {
  CpuCostModelOptions options;
  if (config.intra_op_parallelism_threads() > 0) {
    options.threads = config.intra_op_parallelism_threads();
  }
  const auto& extra_options = config.debug_options().xla_backend_extra_options();
  return ApplyOverrides(
      options, [&extra_options](absl::string_view key) -> const std::string* {
        auto it = extra_options.find(key);
        return it == extra_options.end() ? nullptr : &it->second;
      });
}

std::string CpuCostModelOptions::ToString() const {
  return absl::StrFormat(
      "CpuCostModelOptions{threads=%d, flops_per_ns_per_thread=%g, "
      "transcendentals_per_ns_per_thread=%g, l2_bytes_per_thread=%d, "
      "llc_bytes=%d, l2_bw_per_thread=%g, llc_bw=%g, dram_bw=%g, "
      "thunk_overhead_ns=%g, vectorization_penalty=%g, "
      "max_code_duplication=%d, code_size_penalty_ns=%g}",
      threads, flops_per_ns_per_thread, transcendentals_per_ns_per_thread,
      l2_bytes_per_thread, llc_bytes, l2_bw_per_thread, llc_bw, dram_bw,
      thunk_overhead_ns, vectorization_penalty, max_code_duplication,
      code_size_penalty_ns);
}

bool DefeatsVectorization(const HloInstruction& instr) {
  switch (instr.opcode()) {
    case HloOpcode::kGather:
    case HloOpcode::kDynamicSlice:
    case HloOpcode::kDynamicUpdateSlice:
      return true;
    case HloOpcode::kConcatenate:
      return ConcatenatesMinorDimension(instr);
    case HloOpcode::kFusion:
      for (const HloInstruction* fused :
           instr.fused_instructions_computation()->instructions()) {
        if (fused->opcode() != HloOpcode::kFusion &&
            DefeatsVectorization(*fused)) {
          return true;
        }
      }
      return false;
    default:
      return false;
  }
}

double CpuPerformanceModel::EffectiveBandwidth(
    int64_t working_set_bytes) const {
  // The tier boundaries have to be monotonic, or a smaller tier shadows the
  // larger ones and they become unreachable.
  //
  // l2_bytes_per_thread * threads is the aggregate L2 across the thread pool.
  // On a many-core machine that exceeds the last level cache -- with the
  // defaults and 224 threads it is 224 MiB against a 32 MiB LLC -- and then
  // every working set below 224 MiB is priced at aggregate L2 bandwidth
  // (14 TB/s), the LLC and DRAM tiers never fire at all, and the memory side
  // of the model is inert. That is not a hypothetical: it is what this model
  // was doing, and it is why sweeping dram_bw had no measurable effect.
  //
  // Data larger than the last level cache cannot be resident anywhere, however
  // the threads are arranged, so cap the L2 tier there.
  const int64_t l2_capacity = std::min(
      options_.l2_bytes_per_thread * options_.threads, options_.llc_bytes);
  if (working_set_bytes <= l2_capacity) {
    return options_.l2_bw_per_thread * options_.threads;
  }
  if (working_set_bytes <= options_.llc_bytes) {
    return options_.llc_bw;
  }
  return options_.dram_bw;
}

absl::Duration CpuPerformanceModel::ComputeTime(
    int64_t flops, int64_t transcendentals) const {
  const double threads = static_cast<double>(options_.threads);
  return absl::Nanoseconds(
      flops / (threads * options_.flops_per_ns_per_thread) +
      transcendentals / (threads * options_.transcendentals_per_ns_per_thread));
}

namespace {

// exec_time = max(compute, memory) + thunk_overhead, with the two halves kept
// so a regression can be blamed on a term.
CpuEstimateRunTimeData MakeEstimate(const CpuPerformanceModel& model,
                                    int64_t flops, int64_t transcendentals,
                                    int64_t bytes_read, int64_t bytes_written,
                                    double compute_multiplier) {
  CpuEstimateRunTimeData data;
  data.flops = flops;
  data.transcendentals = transcendentals;
  data.bytes_read = bytes_read;
  data.bytes_written = bytes_written;

  data.compute_time =
      compute_multiplier * model.ComputeTime(flops, transcendentals);

  const int64_t working_set = bytes_read + bytes_written;
  data.memory_time =
      absl::Nanoseconds(working_set / model.EffectiveBandwidth(working_set));

  data.exec_time = std::max(data.compute_time, data.memory_time) +
                   absl::Nanoseconds(model.options().thunk_overhead_ns);
  return data;
}

}  // namespace

absl::StatusOr<CpuEstimateRunTimeData>
CpuPerformanceModel::EstimateRunTimeForInstruction(
    const HloInstruction* instr, const HloCostAnalysis* cost_analysis) {
  auto it = cache_.find(instr);
  if (it != cache_.end()) {
    return it->second;
  }

  CpuEstimateRunTimeData data =
      MakeEstimate(*this, cost_analysis->flop_count(*instr),
                   cost_analysis->transcendental_count(*instr),
                   BytesRead(*cost_analysis, *instr),
                   BytesWritten(*cost_analysis, *instr),
                   DefeatsVectorization(*instr)
                       ? options_.vectorization_penalty
                       : 1.0);
  cache_.emplace(instr, data);
  return data;
}

absl::StatusOr<CpuRunTimes> CpuPerformanceModel::EstimateRunTimes(
    const HloInstruction* producer, const HloCostAnalysis* cost_analysis,
    absl::Span<HloInstruction* const> fused_consumers) {
  ABSL_ASSIGN_OR_RETURN(CpuEstimateRunTimeData producer_data,
                        EstimateRunTimeForInstruction(producer, cost_analysis));

  // Fusing the producer in can cost every consumer its vectorisation.
  const double fused_compute_multiplier =
      DefeatsVectorization(*producer) ? options_.vectorization_penalty : 1.0;

  CpuRunTimes result;
  result.time_unfused = producer_data.exec_time;
  result.time_fused = absl::ZeroDuration();

  for (const HloInstruction* consumer : fused_consumers) {
    ABSL_ASSIGN_OR_RETURN(
        CpuEstimateRunTimeData consumer_data,
        EstimateRunTimeForInstruction(consumer, cost_analysis));
    result.time_unfused += consumer_data.exec_time;

    // Fused, this consumer recomputes the producer's arithmetic itself, and
    // reads the producer's inputs instead of the producer's output. The
    // producer's output is never written, and its thunk disappears.
    const int64_t bytes_from_producer =
        BytesReadFrom(*cost_analysis, *consumer, *producer);
    const int64_t fused_bytes_read =
        std::max<int64_t>(consumer_data.bytes_read - bytes_from_producer, 0) +
        producer_data.bytes_read;

    result.time_fused +=
        MakeEstimate(*this, consumer_data.flops + producer_data.flops,
                     consumer_data.transcendentals +
                         producer_data.transcendentals,
                     fused_bytes_read, consumer_data.bytes_written,
                     fused_compute_multiplier)
            .exec_time;
  }

  // If the producer has users we are not fusing into, it survives as its own
  // thunk and none of its cost is actually saved.
  const bool producer_survives =
      producer->user_count() > static_cast<int64_t>(fused_consumers.size());
  if (producer_survives) {
    result.time_fused += producer_data.exec_time;
  }

  // Charge for the code this fusion duplicates. The producer's body is emitted
  // once per consumer; if the producer disappears, one of those copies
  // replaces the original rather than adding to it.
  const int64_t copies = static_cast<int64_t>(fused_consumers.size());
  const int64_t duplicated_instructions =
      EmittedInstructionCount(*producer) *
      std::max<int64_t>(producer_survives ? copies : copies - 1, 0);
  result.time_fused += absl::Nanoseconds(options_.code_size_penalty_ns *
                                         duplicated_instructions);

  return result;
}

}  // namespace xla::cpu
