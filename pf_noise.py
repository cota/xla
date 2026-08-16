#!/usr/bin/env python3
"""Bootstrap the geomean noise floor as a function of rep count.

Pools all reps from two same-configuration tags (which by construction differ
only by noise), then resamples to answer: "with N reps per tag, how big does a
geomean speedup have to be before it is not noise?"
"""
import argparse
import json
import math
import pathlib
import random
import statistics

import pf_bench

REPO = pathlib.Path(__file__).resolve().parent
RESULTS = REPO / "pf_results"
PREFIX = "BM_HloModule/"


def pool(tags):
    """-> {bench: [real_time per rep, ...]} pooled across tags."""
    data = {}
    for tag in tags:
        for rf in sorted((RESULTS / tag).glob("rep*.json")):
            for b in json.loads(rf.read_text())["benchmarks"]:
                name = b["name"].removesuffix("/process_time")
                if name.startswith(PREFIX):
                    data.setdefault(name[len(PREFIX):], []).append(b["real_time"])
    return data


def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def trial(data, n, rng):
    """Split each benchmark's samples into two disjoint groups of n, compare."""
    ratios = []
    for samples in data.values():
        if len(samples) < 2 * n:
            return None
        picked = rng.sample(samples, 2 * n)
        a, b = picked[:n], picked[n:]
        ratios.append(statistics.median(a) / statistics.median(b))
    return geomean(ratios)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tags", nargs="*", default=["baseline-a", "baseline-b"])
    ap.add_argument("--only", default=None,
                    help="comma-separated benchmark names to restrict to; "
                         "use 'fast' for pf_bench.FAST_SET. Lets the noise "
                         "floor for a new subset be recomputed from existing "
                         "samples, with no re-measurement.")
    args = ap.parse_args()
    tags = args.tags or ["baseline-a", "baseline-b"]
    data = pool(tags)
    if args.only:
        if args.only == "fast":
            keep = set(pf_bench.FAST_SET)
        else:
            keep = set(args.only.split(","))
        missing = keep - set(data)
        if missing:
            raise SystemExit(f"not present in {tags}: {sorted(missing)}")
        data = {k: v for k, v in data.items() if k in keep}
    n_samples = min(len(v) for v in data.values())
    print(f"pooled tags {tags}: {len(data)} benchmarks, {n_samples} samples each\n")
    print(f"{'reps/tag':>9} {'p50 |dev|':>10} {'p90 |dev|':>10} {'p99 |dev|':>10}"
          f"  {'=> detection threshold':>24}")
    rng = random.Random(1234)
    for n in range(1, n_samples // 2 + 1):
        devs = []
        for _ in range(20000):
            g = trial(data, n, rng)
            if g is not None:
                devs.append(abs(g - 1.0) * 100)
        devs.sort()
        p50 = devs[len(devs) // 2]
        p90 = devs[int(len(devs) * 0.90)]
        p99 = devs[int(len(devs) * 0.99)]
        print(f"{n:>9} {p50:>9.2f}% {p90:>9.2f}% {p99:>9.2f}%"
              f"  {'beat ' + format(p99, '.1f') + '% to be real':>24}")
    print("\n'dev' = how far a same-vs-same geomean lands from 1.000.")
    print("A real win must exceed the p99 column for the rep count you used.")


if __name__ == "__main__":
    main()
