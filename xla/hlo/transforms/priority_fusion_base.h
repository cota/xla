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

#ifndef XLA_HLO_TRANSFORMS_PRIORITY_FUSION_BASE_H_
#define XLA_HLO_TRANSFORMS_PRIORITY_FUSION_BASE_H_

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/hlo/analysis/hlo_dfs_reachability.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/service/instruction_fusion.h"
#include "xla/tsl/platform/threadpool.h"

namespace xla {

// Backend-neutral machinery for cost-model-driven ("priority") fusion.
//
// This is the mechanism originally written for XLA:GPU
// (xla/backends/gpu/transforms/priority_fusion.h), lifted out so that other
// backends can reuse it. Each fusible producer is assigned
//
//     priority = time_unfused - time_fused
//
// by a backend-supplied cost model. Producers live in a max-priority queue; the
// best one is fused into all of its consumers, and the priorities of the
// affected neighbours are recomputed. See PriorityFusionBase below for the full
// description of the algorithm.
//
// Nothing here may depend on a specific backend: the queue, the update
// bookkeeping, the reachability/cycle checks and the HLO surgery live in this
// file, and everything that requires backend knowledge ("is this fusible?",
// "can these two fuse?", "what is this fusion worth?") is a virtual hook.

// Observer for structured logging of fusion decisions. Backends that want a
// machine-readable trace of the pass (XLA:GPU dumps a FusionProcessDumpProto)
// implement this and hand an instance to the queue; passing nullptr disables
// logging. It is deliberately an observer: it may not influence any decision.
//
// Calls may arrive from multiple threads (see PriorityFusionQueueBase's thread
// pool), so implementations must be thread-safe.
class PriorityFusionLogger {
 public:
  virtual ~PriorityFusionLogger() = default;

  // `producer` was fused into `consumer`, producing `fusion`.
  virtual void LogFusion(const HloInstruction& fusion,
                         const HloInstruction& producer,
                         const HloInstruction& consumer) {}

  // `producer` cannot be fused into all of its users, and is therefore not a
  // fusion candidate at all.
  virtual void LogProducerIneligible(const HloInstruction& producer,
                                     absl::string_view reason) {}

  // The cost model priced `producer` together with its current users.
  virtual void LogPriorityUpdate(const HloInstruction& producer,
                                 absl::Duration time_fused,
                                 absl::Duration time_unfused) {}
};

// The priority queue of fusion candidates for a single computation.
//
// Owns the queue and every invariant that goes with it: which producers are
// enqueued, when their priorities go stale, the reachability information used
// to reject fusions that would create a cycle, and the (producer, consumer) ->
// FusionDecision cache. Subclasses answer questions about the backend; they
// never touch the queue.
class PriorityFusionQueueBase {
 public:
  // A producer's priority is the wall time the fusion is expected to save.
  using Priority = absl::Duration;

  // `cost_analysis` must outlive this object. It is run over `computation` by
  // Initialize() and kept up to date as instructions are fused.
  // `thread_pool` may be null, in which case priorities are computed serially.
  // `logger` may be null.
  PriorityFusionQueueBase(HloComputation* computation,
                          HloCostAnalysis* cost_analysis,
                          tsl::thread::ThreadPool* thread_pool,
                          PriorityFusionLogger* logger);
  virtual ~PriorityFusionQueueBase() = default;

  PriorityFusionQueueBase(const PriorityFusionQueueBase&) = delete;
  PriorityFusionQueueBase& operator=(const PriorityFusionQueueBase&) = delete;

  // Runs the cost analysis over the computation and seeds the queue. Must be
  // called exactly once, before any other method. This is separate from the
  // constructor because it calls virtual hooks.
  absl::Status Initialize();

  // Pops the highest-priority producer. Returns false when the queue is
  // exhausted. On success `current_producer()` and `current_consumers()`
  // describe the fusion to perform.
  bool DequeueNextProducer();

  HloInstruction* current_producer() { return current_producer_; }
  const std::vector<HloInstruction*>& current_consumers() {
    return current_consumers_;
  }

  // Recomputes the priorities of every instruction marked dirty since the last
  // call. Cost analysis is refreshed first: priorities computed from a stale
  // cost analysis are silently wrong, so the base owns that ordering.
  absl::Status UpdatePriorities();

  // Drops all cached information about `instruction`. It may be either the
  // producer or a consumer of the fusion that was just performed, and it may
  // already have been detached from the computation -- which is why the id it
  // had before the fusion has to be passed in rather than read back out of it.
  void InvalidateCaches(HloInstruction* instruction, int64_t unique_id);

  // Drops `instruction` from the queue entirely.
  virtual void RemoveInstruction(HloInstruction* instruction);

  // Announces an imminent fusion (logging only).
  void PreFusion(HloInstruction* producer, HloInstruction* consumer);

  // Updates the queue after `original_producer` was fused into
  // `original_consumer`, yielding `fusion`. Both originals may already have
  // been detached from the computation; they can still be dereferenced.
  // Subclasses that override this must call the base implementation; the two
  // are independent, so it may be called at any point in the override.
  virtual void OnFusingInstruction(HloInstruction* fusion,
                                   HloInstruction* original_producer,
                                   HloInstruction* original_consumer,
                                   int64_t original_consumer_operand_index,
                                   int64_t original_consumer_unique_id,
                                   bool use_multi_output_fusion);

  // If the backend wants `producer` fused into a single specific consumer
  // (multi-output fusion) rather than into all of its users, returns that
  // consumer. The default is "fuse into all users".
  virtual std::optional<HloInstruction*> GetPreferredConsumer(
      HloInstruction* producer) {
    return std::nullopt;
  }

  // Called once per dequeued producer, after all of its consumers have been
  // fused and before the producer is removed, so that a backend can snapshot
  // whatever it needs for the upcoming priority update. Anything a backend
  // stores here lives until the next call, mirroring the lifetime of
  // NewConsumersOf().
  virtual void PrepareForPriorityUpdate() {}

  // Bitcasts are free, so they are fused eagerly and are not required to be
  // fusible into all of their users. The default accepts bitcasts that do not
  // change the bit width.
  virtual bool IsFusibleBitcast(const HloInstruction& instr);

 protected:
  // ---------------------------------------------------------------------
  // Backend hooks. These answer questions; they must not mutate queue state.
  // ---------------------------------------------------------------------

  // Can this instruction appear inside a fusion at all?
  virtual bool IsFusible(const HloInstruction& instr) = 0;

  // Can `producer` be fused into `consumer`? Uncached; call CanFuseCached().
  virtual FusionDecision CanFuse(HloInstruction* producer,
                                 HloInstruction* consumer) = 0;

  // What is fusing `producer` into `consumers` worth? This is the cost model.
  virtual absl::StatusOr<Priority> EstimateBenefit(
      HloInstruction* producer,
      absl::Span<HloInstruction* const> consumers) = 0;

  // The priority of `producer` given its current operands and users. The
  // default implements the generic policy (bitcasts first, constants last,
  // producers that cannot be fused into every user are ineligible, everything
  // else is priced by EstimateBenefit). Backends with extra policy — XLA:GPU
  // falls back to multi-output fusion here — override it.
  virtual absl::StatusOr<Priority> CalculateProducerPriority(
      HloInstruction* producer);

  // Gives the backend a chance to warm its cost-model caches for `instruction`.
  virtual absl::Status PrimeCostModel(HloInstruction* instruction) {
    return absl::OkStatus();
  }

  // Drops backend-owned cached information about `instruction`. Called from
  // InvalidateCaches(). `instruction` is dereferenceable but may already have
  // been detached from its computation, so use `unique_id` rather than
  // instruction->unique_id(), which CHECK-fails on a detached instruction.
  virtual void InvalidateBackendCaches(HloInstruction* instruction,
                                       int64_t unique_id) {}

  // Called at the end of a successful DequeueNextProducer().
  virtual void OnProducerDequeued() {}

  // ---------------------------------------------------------------------
  // Services the base offers to subclasses.
  // ---------------------------------------------------------------------

  // CanFuse() memoised on (producer, consumer).
  FusionDecision CanFuseCached(HloInstruction* producer,
                               HloInstruction* consumer);

  // True if every non-bitcast user of `producer` can absorb it.
  FusionDecision CanFuseWithAllNonBitcastUsers(HloInstruction* producer);

  // True if fusing `producer` into `consumer` would create a cycle, i.e. some
  // operand of `consumer` is reachable from `producer` along user edges.
  bool OperandReachableFromProducer(const HloInstruction* producer,
                                    const HloInstruction* consumer);

  // The priority `producer` currently sits at, if it is in the queue.
  std::optional<Priority> GetCurrentPriority(HloInstruction* producer) const;

  // The consumers `operand` has gained since the last UpdatePriorities().
  absl::Span<HloInstruction* const> NewConsumersOf(HloInstruction* operand);

  // Every instruction that has gained a consumer since the last
  // UpdatePriorities(), i.e. every valid argument to NewConsumersOf().
  std::vector<HloInstruction*> OperandsWithNewConsumers() const;

  // Records that `producer` is not a fusion candidate, for the dump formats.
  void LogProducerIneligible(HloInstruction* producer,
                             const FusionDecision& decision);

  HloComputation* computation() { return computation_; }
  HloCostAnalysis* cost_analysis() { return cost_analysis_; }
  PriorityFusionLogger* logger() { return logger_; }
  bool dump_fusion_visualization() const { return dump_fusion_visualization_; }

 private:
  // Computes priorities for `instructions` (fanned out over the thread pool if
  // there is one) and inserts them into the queue, replacing any stale entry.
  // Instructions with a negative priority are dropped from the queue.
  absl::Status ComputeAndSetPriorities(
      const std::vector<HloInstruction*>& instructions);

  absl::StatusOr<std::vector<Priority>> ComputePriorities(
      const std::vector<HloInstruction*>& instructions);

  HloComputation* computation_;
  HloCostAnalysis* cost_analysis_;
  tsl::thread::ThreadPool* thread_pool_;
  PriorityFusionLogger* logger_;

  // The priority queue of producers, implemented as an ordered map keyed by
  // (priority, unique id); the id breaks ties deterministically.
  using PriorityQueue = std::map<std::pair<Priority, int64_t>, HloInstruction*>;
  PriorityQueue producer_priority_queue_;

  // Reverse index into `producer_priority_queue_`.
  absl::flat_hash_map<HloInstruction*, PriorityQueue::iterator> reverse_map_;

  HloInstruction* current_producer_ = nullptr;
  std::vector<HloInstruction*> current_consumers_;

  // Producers whose priority went stale because a neighbour was fused. Updates
  // are deferred until the current producer is fully processed, so that we
  // recompute each priority at most once per fusion step.
  absl::flat_hash_set<HloInstruction*> to_update_priority_;
  absl::flat_hash_map<HloInstruction*, std::vector<HloInstruction*>>
      operands_to_new_consumers_;

  // Memoised CanFuse(). An entry is invalidated when either instruction is
  // modified. Written from the thread pool, hence the mutex: writing to a
  // flat_hash_map is not thread-safe even for distinct keys.
  absl::flat_hash_map<
      const HloInstruction*,
      absl::flat_hash_map<const HloInstruction*, FusionDecision>>
      can_fuse_cache_ ABSL_GUARDED_BY(can_fuse_cache_mutex_);
  mutable absl::Mutex can_fuse_cache_mutex_;

  // Answers "is a an ancestor of b", for cycle avoidance.
  std::unique_ptr<HloDfsReachability> reachability_;

  bool dump_fusion_visualization_;
};

// PriorityFusion is a fusion pass driven by a cost model rather than by a fixed
// set of rules. Every fusible producer is assigned a priority
//
//   priority = time_unfused - time_fused
//
// (if fusing requires duplicating the producer, the cost model accounts for the
// duplication). The algorithm is:
//
// 1. For each producer, ask the cost model what fusing it into all of its
//    consumers would buy.
// 2. Put every producer with a positive benefit into a priority queue.
// 3. Pop the highest-priority producer.
// 4. Fuse it into its consumers, creating a new fusion or merging into an
//    existing one.
// 5. Recompute the priorities of the operands of the instructions involved and
//    of any instruction whose consumers changed.
// 6. Repeat from 3 until the queue is empty.
//
// Example: A -> B -> C, all fusible, so A and B are the fusible producers.
//   P(A) = benefit of fusing A into B = 10, P(B) = benefit of B into C = 5.
//   Queue is [(A,10), (B,5)]. A is popped and fused into B; the graph becomes
//   fusion(A+B) -> C; P(fusion(A+B)) = 8 and the queue is [(fusion(A+B),8)];
//   that is popped and fused into C; the queue is empty and fusion terminates.
//
// Backends subclass this, supply a queue (CreateQueue) and answer the few
// module-level questions below.
class PriorityFusionBase : public HloModulePass {
 protected:
  // Builds the queue for one computation. The returned queue must already have
  // been Initialize()d.
  virtual absl::StatusOr<std::unique_ptr<PriorityFusionQueueBase>> CreateQueue(
      HloComputation* computation) = 0;

  // The FusionKind to tag the fusion of `producer` into `consumer` with.
  virtual HloInstruction::FusionKind ChooseKind(
      const HloInstruction* producer, const HloInstruction* consumer) = 0;

  // Whether the trailing "fuse all small constants" step may fuse `constant`
  // into `user`.
  virtual FusionDecision CanFuseConstant(const HloInstruction* constant,
                                         const HloInstruction* user) = 0;

  // The computations to run fusion on. The default is every computation in the
  // module except fusion computations and computations called from anything
  // other than control flow.
  virtual std::vector<HloComputation*> GetFusibleComputations(
      const HloModule& module,
      const absl::flat_hash_set<absl::string_view>& execution_threads);

  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

  // Performs the HLO surgery for fusing `producer` into `consumer`. Returns the
  // resulting fusion instruction, which is `consumer` itself if `consumer` was
  // already a fusion.
  HloInstruction* Fuse(HloInstruction* producer, HloInstruction* consumer,
                       bool use_multi_output_fusion = false);

 private:
  // Consumes a unit of compiler fuel; returns false once it runs out.
  bool ConsumeFuelForFusion(HloInstruction* producer, HloInstruction* consumer);
};

// True if `instr` is a constant small enough that the emitters will fold it
// into the code rather than read it from memory.
//
// There is no single definition of "small constant" in XLA:
// IrEmitterContext::emit_constant treats only 1-element constants as small,
// while HloPrintOptions::print_large_constants kicks in above 10 elements. This
// matches the emitter.
bool IsSmallConstant(const HloInstruction* instr);

}  // namespace xla

#endif  // XLA_HLO_TRANSFORMS_PRIORITY_FUSION_BASE_H_
