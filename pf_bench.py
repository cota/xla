#!/usr/bin/env python3
"""Benchmark harness for the XLA:CPU priority-fusion work (see PROBLEM.txt).

Runs xla/backends/cpu/benchmarks:hlo_benchmark_test directly out of bazel-bin so
that no bazel workspace lock is taken per run, and so build time can never land
inside a measurement.

Usage:
    # build once
    bazel build -c opt //xla/backends/cpu/benchmarks:hlo_benchmark_test

    # take a measurement
    ./pf_bench.py run --tag baseline --set fast --reps 5
    ./pf_bench.py run --tag pf-on --set fast --reps 5 \
        --xla-flags=--xla_backend_extra_options=xla_cpu_priority_fusion=true

    # compare two measurements
    ./pf_bench.py compare --base baseline --cand pf-on

Design notes (why it looks like this):
  - One process invocation per (tag, rep). Repetitions INSIDE one process would
    share a warmed JIT and allocator state and would understate real variance.
  - Benchmarks within one invocation run sequentially by construction, which is
    what PROBLEM.txt R5 requires. Never run two invocations concurrently.
  - We report BOTH real_time and cpu_time. real_time is the number we optimise;
    cpu_time is reported because the CPU backend uses a thread pool and a
    "win" that is really just extra parallelism shows up as the two diverging.
"""

import argparse
import hashlib
import json
import math
import os
import pathlib
import statistics
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parent
BINARY = REPO / "bazel-bin/xla/backends/cpu/benchmarks/hlo_benchmark_test"
HLO_DIR = REPO / "xla/backends/cpu/benchmarks/hlo"
HUGE_HLO_DIR = REPO / "xla/backends/cpu/benchmarks/huge_hlo"
RESULTS = REPO / "pf_results"

# Iteration subset: fusion-sensitive and reasonably quick.
#
# layer_norm_1x4096x768_bf16 (0.14ms), sum_axis_1x4096x1024_bf16 (0.24ms) and
# mean_axis_1x4096x1024_bf16 (0.25ms) were REMOVED on 2026-08-16. At sub-
# millisecond they carried 10-15% within-tag spread and were largely measuring
# harness overhead, so three toy cases were outvoting resnet50 and gemma3 in the
# geomean. They remain in the "full" set.
#
# TODO: this set is down to 5 and wants 2-3 more fusion-sensitive, >1ms
# benchmarks. Pick them from the full-suite baseline (PROBLEM.txt section 7)
# rather than by guessing.
FAST_SET = [
    "gemma3_1b_flax_call",
    "dlrm_keras_jax_f32_train_step",
    "resnet50_keras_jax_f32",
    "mha_block_1x12x128x64_bf16",
    "jax.b380442861",
]


def hlo_paths(which, explicit=None, listfile=None):
    """Resolve the benchmark set.

    `explicit` (absolute or relative paths) and `listfile` (a file with one path
    per line, blank lines and #-comments ignored) take precedence over `which`.
    They exist so HLOs that live OUTSIDE this repo -- private models that cannot
    be committed or shared -- can be measured with the same protocol, and never
    get copied into the tree. Paths are passed straight through to the benchmark
    binary via --hlo_paths_absolute.
    """
    collected = []
    if listfile:
        for line in pathlib.Path(listfile).read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                collected.append(pathlib.Path(line).expanduser().resolve())
    if explicit:
        collected += [pathlib.Path(x).expanduser().resolve() for x in explicit]
    if collected:
        stems = [p.stem for p in collected]
        dupes = {x for x in stems if stems.count(x) > 1}
        if dupes:
            raise SystemExit(
                f"duplicate benchmark names {sorted(dupes)}: results are keyed "
                "by file stem, so two files with the same name would collide")
        missing = [p for p in collected if not p.exists()]
        if missing:
            raise SystemExit(f"missing HLO files: {missing}")
        return collected

    if which == "fast":
        paths = [HLO_DIR / f"{n}.hlo" for n in FAST_SET]
    elif which == "full":
        paths = sorted(HLO_DIR.glob("*.hlo"))
    elif which == "huge":
        paths = sorted(HUGE_HLO_DIR.glob("*.hlo"))
    elif which == "all":
        paths = sorted(HLO_DIR.glob("*.hlo")) + sorted(HUGE_HLO_DIR.glob("*.hlo"))
    else:
        raise SystemExit(f"unknown set: {which}")
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"missing HLO files: {missing}")
    return paths


def check_machine_idle(threshold=4.0):
    """A loaded machine silently poisons every number below it."""
    load1 = os.getloadavg()[0]
    if load1 > threshold:
        print(
            f"WARNING: 1-minute load average is {load1:.1f}. Measurements taken "
            f"on a busy machine are not comparable. Waiting for it to settle...",
            file=sys.stderr,
        )
        for _ in range(60):
            time.sleep(10)
            load1 = os.getloadavg()[0]
            if load1 <= threshold:
                print(f"load settled to {load1:.1f}, proceeding", file=sys.stderr)
                return
        raise SystemExit(f"load average still {load1:.1f} after 10min; aborting")


def expected_order(paths):
    """The order the benchmark binary runs things in.

    hlo_benchmark_test.cc:149-163 registers EVERY execution benchmark first, in
    --hlo_paths order, and only then every compile benchmark in the same order.
    So the sequence is fully determined by the path list, and the benchmark that
    was in flight when a run died is the first one that never reported.
    """
    stems = [p.stem for p in paths]
    return ([f"BM_HloModule/{s}" for s in stems] +
            [f"BM_CompileHloModule/{s}" for s in stems])


def completed_benchmarks(console_output):
    """Names that reported a result, from the human-readable console format."""
    done = set()
    for line in console_output.splitlines():
        tok = line.split(maxsplit=1)
        if tok and tok[0].startswith(("BM_HloModule/", "BM_CompileHloModule/")):
            done.add(tok[0].removesuffix("/process_time"))
    return done


def run(args):
    if not BINARY.exists():
        raise SystemExit(
            f"{BINARY} not found. Run:\n"
            "  bazel build -c opt //xla/backends/cpu/benchmarks:hlo_benchmark_test"
        )
    paths = hlo_paths(args.set, args.hlo, args.hlo_list)
    outdir = RESULTS / args.tag
    outdir.mkdir(parents=True, exist_ok=True)

    meta = {
        "tag": args.tag,
        # "explicit" when paths were given directly, because args.set still
        # holds its default in that case and would misdescribe the run.
        "set": "explicit" if (args.hlo or args.hlo_list) else args.set,
        "xla_flags": args.xla_flags,
        "reps": args.reps,
        "pin": args.pin,
        "git_sha": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True
        ).stdout.strip(),
        "benchmarks": [p.stem for p in paths],
        "hlo_paths": [str(p) for p in paths],
    }
    (outdir / "meta.json").write_text(json.dumps(meta, indent=2))

    check_machine_idle()
    for rep in range(args.reps):
        out = outdir / f"rep{rep}.json"
        cmd = []
        if args.pin is not None:
            # This box is 2-socket / 2-NUMA / SMT-on. Letting the XLA thread
            # pool float across sockets is a large source of run-to-run
            # variance. Pin to one node, with memory local to it.
            cmd += ["numactl", f"--cpunodebind={args.pin}", f"--membind={args.pin}"]
        cmd += [
            str(BINARY),
            "--hlo_paths_absolute",
            "--hlo_paths=" + ",".join(str(p) for p in paths),
            "--benchmark_filter=.",
            # Console stays human-readable ON PURPOSE: it prints one line per
            # benchmark AS IT COMPLETES, which is the only way to identify the
            # benchmark that was in flight when a run dies. The machine-readable
            # results are unaffected -- they go to --benchmark_out below, which
            # is written once at the end and is therefore lost on a crash.
            f"--benchmark_out={out}",
            "--benchmark_out_format=json",
        ]
        if args.xla_flags:
            cmd.append(f"--xla_flags={args.xla_flags}")
        print(f"[{args.tag}] rep {rep + 1}/{args.reps} ...", flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        # ALWAYS keep the full streams. A crashing run is the one whose output
        # matters most and the one that used to be discarded: the previous code
        # printed the last 4000 characters to a terminal and kept nothing, so a
        # signal, a stack trace and any "failed to allocate" line above it were
        # gone the moment the scrollback was lost.
        log = outdir / f"rep{rep}.log"
        log.write_text(
            f"$ {' '.join(cmd)}\n\n===== stdout =====\n{proc.stdout}"
            f"\n===== stderr =====\n{proc.stderr}"
        )
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout[-4000:])
            sys.stderr.write(proc.stderr[-4000:])
            print(f"\nfull output kept at {log}", file=sys.stderr)
            done = completed_benchmarks(proc.stdout)
            expected = expected_order(paths)
            pending = [b for b in expected if b not in done]
            if pending:
                print(f"died in or before: {pending[0]}"
                      f"   ({len(done)}/{len(expected)} completed)",
                      file=sys.stderr)
            raise SystemExit(f"benchmark failed (rc={proc.returncode})")
        print(f"    done in {time.time() - t0:.0f}s -> {out}", flush=True)


def load(tag):
    """-> {bench_name: {"real": [...], "cpu": [...]}} across reps."""
    outdir = RESULTS / tag
    if not outdir.exists():
        raise SystemExit(f"no results for tag '{tag}' ({outdir})")
    data = {}
    reps = sorted(outdir.glob("rep*.json"))
    if not reps:
        raise SystemExit(f"no rep*.json under {outdir}")
    for rf in reps:
        blob = json.loads(rf.read_text())
        for b in blob["benchmarks"]:
            # "BM_HloModule/name/process_time" -> "BM_HloModule/name"
            name = b["name"].removesuffix("/process_time")
            d = data.setdefault(name, {"real": [], "cpu": []})
            d["real"].append(b["real_time"])
            d["cpu"].append(b["cpu_time"])
    return data


def stats(vals):
    med = statistics.median(vals)
    spread = (max(vals) - min(vals)) / med * 100 if med else 0.0
    return med, spread


def resolve_only(spec):
    """--only SPEC -> a set of benchmark STEMS, or None for 'everything'.

    SPEC is one of:
      fast              the iteration subset (FAST_SET)
      public            every stem committed under xla/backends/cpu/benchmarks/hlo/
      private           everything that is NOT public (the complement)
      @FILE             one stem per line, # comments allowed
      a,b,c             an explicit comma-separated list

    'public'/'private' exist so a run over a SUPERSET of the committed suite can
    be split into "the benchmarks the published numbers were measured on" and
    "the ones that are new", with no re-measurement. When a result inverts, that
    split is the first thing to look at.
    """
    if not spec:
        return None
    if spec == "fast":
        return set(FAST_SET)
    if spec in ("public", "private"):
        return {"__%s__" % spec}
    if spec.startswith("@"):
        out = set()
        for line in pathlib.Path(spec[1:]).read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                out.add(line)
        return out
    return {s.strip() for s in spec.split(",") if s.strip()}


def anon_id(stem):
    """Stable, name-free id for a benchmark stem.

    Same stem -> same id in every tag and in both the exec and compile tables,
    so per-benchmark rows from a private HLO set can be shared and cross-
    referenced without disclosing the model names.
    """
    return "h" + hashlib.sha256(stem.encode()).hexdigest()[:8]


def compare(args):
    base, cand = load(args.base), load(args.cand)
    names = sorted(set(base) & set(cand))
    if not names:
        raise SystemExit("no benchmarks in common")

    only = resolve_only(getattr(args, "only", None))
    if only is not None:
        keep = lambda stem: stem in only
        if only == {"__public__"} or only == {"__private__"}:
            public = {f.stem for f in HLO_DIR.glob("*.hlo")}
            if not public:
                raise SystemExit(f"no .hlo files under {HLO_DIR}")
            if only == {"__public__"}:
                keep = lambda stem: stem in public
            else:
                keep = lambda stem: stem not in public
        names = [n for n in names if keep(n.split("/", 1)[1])]
    if not names:
        raise SystemExit("--only selected no benchmarks")

    for prefix, title in (
        ("BM_HloModule/", "EXECUTION (real_time)"),
        ("BM_CompileHloModule/", "COMPILE (real_time)"),
    ):
        rows = [n for n in names if n.startswith(prefix)]
        if not rows:
            continue
        print(f"\n=== {title}: {args.cand} vs {args.base} ===")
        print(
            f"{'benchmark':<44} {'base(ms)':>10} {'cand(ms)':>10} "
            f"{'speedup':>8} {'b%spr':>7} {'c%spr':>7}"
        )
        ratios = []
        for n in rows:
            b_med, b_spr = stats(base[n]["real"])
            c_med, c_spr = stats(cand[n]["real"])
            ratio = b_med / c_med if c_med else float("nan")
            ratios.append(ratio)
            stem = n[len(prefix) :]
            short = (anon_id(stem) if args.anon else stem)[:43]
            print(
                f"{short:<44} {b_med / 1e6:>10.3f} {c_med / 1e6:>10.3f} "
                f"{ratio:>7.3f}x {b_spr:>6.1f}% {c_spr:>6.1f}%"
            )
        geo = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
        worst = min(ratios)
        print(f"{'GEOMEAN':<44} {'':>10} {'':>10} {geo:>7.3f}x")
        print(f"{'WORST':<44} {'':>10} {'':>10} {worst:>7.3f}x")
        print("(speedup > 1.0 means the candidate is faster)")

    print(
        "\nNOTE: compare the speedups above against the measured noise floor "
        "(a baseline-vs-baseline comparison). Anything inside it is not a result."
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="take a measurement")
    r.add_argument("--tag", required=True)
    r.add_argument("--set", default="fast", choices=["fast", "full", "huge", "all"])
    r.add_argument("--hlo", nargs="+", metavar="PATH",
                   help="absolute path(s) to .hlo files anywhere on disk; "
                        "overrides --set. For HLOs outside this repo.")
    r.add_argument("--hlo-list", dest="hlo_list", metavar="FILE",
                   help="file with one HLO path per line (# comments allowed); "
                        "overrides --set.")
    r.add_argument("--reps", type=int, default=5)
    r.add_argument("--xla-flags", dest="xla_flags", default="")
    r.add_argument("--pin", type=int, default=None, metavar="NUMA_NODE",
                   help="pin to a NUMA node via numactl (cuts variance a lot "
                        "on this 2-socket box; use the SAME node for every tag "
                        "you intend to compare)")
    r.set_defaults(func=run)

    c = sub.add_parser("compare", help="compare two measurements")
    c.add_argument("--base", required=True)
    c.add_argument("--cand", required=True)
    c.add_argument("--only", default=None, metavar="SPEC",
                   help="restrict to a subset: 'fast', 'public' (the stems "
                        "committed under benchmarks/hlo/), 'private' (the "
                        "complement), '@FILE' (one stem per line) or a "
                        "comma-separated list. Lets a run over a superset of "
                        "the committed suite be split without re-measuring.")
    c.add_argument("--anon", action="store_true",
                   help="replace benchmark names with stable hashed ids, so "
                        "per-benchmark rows from private HLOs can be shared. "
                        "The same stem gets the same id in every tag and in "
                        "both tables.")
    c.set_defaults(func=compare)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
