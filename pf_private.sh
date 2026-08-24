#!/bin/bash
# Private-HLO evaluation for the priority-fusion project (PROBLEM.txt D49).
#
# Runs the six arms described in section 7b's "mine-*" convention against a set
# of HLOs that live OUTSIDE this repo. Nothing is copied into the tree; only
# pf_results/mine-*/ (timings + meta.json) is produced.
#
# Usage:
#   bazel build -c opt //xla/backends/cpu/benchmarks:hlo_benchmark_test   # once
#   ./pf_private.sh /abs/path/to/hlo_list.txt [reps] [arms]
#
# hlo_list.txt: one absolute path per line, '#' comments allowed.
# arms: comma-separated subset of base,pf,cap15,both,base-b,nofuse (default
# all of them). Use it to fill in arms a previous session did not finish --
# after the 2026-08-24 run that is base-b,nofuse (see D52).
# Arms run serially by construction (R5). Do NOT build while this runs.
set -euo pipefail

LIST="${1:?usage: pf_private.sh <hlo_list.txt> [reps] [arms]}"
REPS="${2:-3}"
ARMS="${3:-base,pf,cap15,both,base-b,nofuse}"
cd "$(dirname "$0")"

want() { [[ ",$ARMS," == *",$1,"* ]]; }

run() {  # run <arm> <tag> <reps> [xla-flags]
  local arm=$1; shift
  want "$arm" || { echo "=== skipping $1 ==="; return 0; }
  echo "=== $1 (${2} reps) ${3:-defaults} ==="
  if [[ -n "${3:-}" ]]; then
    ./pf_bench.py run --tag "$1" --reps "$2" --hlo-list "$LIST" --xla-flags="$3"
  else
    ./pf_bench.py run --tag "$1" --reps "$2" --hlo-list "$LIST"
  fi
}

PF='--xla_backend_extra_options=xla_cpu_priority_fusion=true,xla_cpu_pf_thunk_overhead_ns=30,xla_cpu_pf_code_size_penalty_ns=1'
CAP15='--xla_backend_extra_options=xla_cpu_max_parallel_tasks=15'
PFCAP15='--xla_backend_extra_options=xla_cpu_priority_fusion=true,xla_cpu_pf_code_size_penalty_ns=1,xla_cpu_max_parallel_tasks=15'

run base    mine-base    "$REPS"
run pf      mine-pf      "$REPS" "$PF"
run cap15   mine-cap15   "$REPS" "$CAP15"
run both    mine-both    "$REPS" "$PFCAP15"
# base-b runs LAST on purpose: it brackets the whole session, so machine drift
# during it shows up as base-vs-base-b deviation rather than hiding in an arm.
run base-b  mine-base-b  "$REPS"
# Scale of the pie. 1 rep only: unfused is >5x slower on some modules (D51).
run nofuse  mine-nofuse  1       '--xla_disable_hlo_passes=fusion'

echo
echo "########## noise floor for THIS set ##########"
./pf_noise.py mine-base mine-base-b || true
for pair in "mine-base mine-pf" "mine-base mine-cap15" "mine-base mine-both" \
            "mine-cap15 mine-both" "mine-base mine-nofuse"; do
  set -- $pair
  echo; echo "########## $1 -> $2 ##########"
  ./pf_bench.py compare --base "$1" --cand "$2" || true
done
