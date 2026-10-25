#!/usr/bin/env python3
"""Judge table for scripts/dspark_retune_gpu.sh.

Usage: dspark_retune_judge.py RUN_DIR ARM [ARM ...]
Reads per arm: acc-ARM.json (dspark_acceptance.py), b1-ARM.json / b2-ARM.json (dspark_adapt_bench2.py), sc-ARM.txt
(kl_selfconsistency.py output). Prints tok/s B=1 per category, B=2 aggregate per category, AL, per-position acceptance,
self-consistency, and greedy equality of the B=1 texts against the first arm (p_min truncation must not change output).
"""
from __future__ import annotations

import json
import os
import sys

CATS = ("code", "structured", "math", "chat", "prose", "multilingual")


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def judge(run_dir: str, arms: list[str]) -> str:
    rows = []
    base_b1 = load(os.path.join(run_dir, f"b1-{arms[0]}.json")) if arms else None
    for arm in arms:
        acc = load(os.path.join(run_dir, f"acc-{arm}.json"))
        b1 = load(os.path.join(run_dir, f"b1-{arm}.json"))
        b2 = load(os.path.join(run_dir, f"b2-{arm}.json"))
        sc = "n/a"
        try:
            with open(os.path.join(run_dir, f"sc-{arm}.txt")) as f:
                for line in f:
                    if line.startswith("SELF-CONSISTENCY"):
                        sc = line.split()[1].rstrip(":")
        except OSError:
            pass
        same = "n/a"
        if base_b1 and b1:
            if arm == arms[0]:
                same = "ref"
            else:
                diff = [c for c in base_b1 if c in b1 and b1[c].get("texts") != base_b1[c].get("texts")]
                same = "same" if not diff else "DIFF:" + ",".join(diff)
        rows.append((arm, acc, b1, b2, sc, same))

    out = []
    hdr = f"{'arm':16s} " + " ".join(f"{c[:5]:>6s}" for c in CATS) + f" {'AL':>5s} {'pos0..4':>24s} {'sc':>5s} {'greedy':>8s}"
    out.append("B=1 tok/s per category (dspark_acceptance.py), AL = tokens/step over all categories")
    out.append(hdr)
    for arm, acc, b1, b2, sc, same in rows:
        if not acc:
            out.append(f"{arm:16s} (no acc json)")
            continue
        toks = sum(v["tokens"] for v in acc.values())
        drafts = sum(v["drafts"] for v in acc.values())
        pos = [0.0] * 5
        for v in acc.values():
            for k, p in v["pos"].items():
                i = int(k)
                if i < 5:
                    pos[i] += p * v["drafts"]
        pos = [p / max(drafts, 1) for p in pos]
        cells = " ".join(f"{acc[c]['tok_s']:6.1f}" if c in acc else f"{'-':>6s}" for c in CATS)
        out.append(f"{arm:16s} {cells} {toks / max(drafts, 1):5.2f} {' '.join(f'{p:.2f}' for p in pos):>24s} {sc:>5s} {same:>8s}")
    out.append("")
    out.append("B=2 aggregate tok/s per category (dspark_adapt_bench2.py --b2; two distinct prompts, sum of both streams / wall)")
    out.append(f"{'arm':16s} " + " ".join(f"{c[:5]:>6s}" for c in ("code", "prose", "structured", "chat")) + f" {'AL(b2)':>7s}")
    for arm, acc, b1, b2, sc, same in rows:
        if not b2:
            out.append(f"{arm:16s} (no b2 json)")
            continue
        cells = " ".join(f"{b2[c]['tok_s']:6.1f}" if c in b2 else f"{'-':>6s}" for c in ("code", "prose", "structured", "chat"))
        toks = sum(v["tokens"] for v in b2.values())
        steps = sum(v["steps"] for v in b2.values())
        out.append(f"{arm:16s} {cells} {toks / max(steps, 1):7.2f}")
    out.append("")
    out.append("B=1 tok/s (dspark_adapt_bench2.py, rep 2 of 2): " + "; ".join(
        f"{arm}: " + " ".join(f"{c[:5]} {b1[c]['tok_s']:.1f}" for c in b1) for arm, _, b1, _, _, _ in rows if b1))
    return "\n".join(out)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    print(judge(sys.argv[1], sys.argv[2:]))
