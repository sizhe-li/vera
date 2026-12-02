"""Summaries of per-episode evaluation files.

    python -m vera.eval.report results.jsonl [--rule NAME]

A rate is printed as ``k of n (p% ± se)``, se being the binomial standard error, next to a
Wilson 95% interval. Episodes on the same start are not independent, so when a file has
several episodes per start the report adds a 95% interval from resampling starts and a
per-start table.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from vera.eval.rules import RULES


def k_of_n(k: int, n: int) -> str:
    if n == 0:
        return "0 of 0"
    p = k / n
    se = math.sqrt(p * (1 - p) / n)
    return f"{k} of {n} ({100 * p:.1f}% ± {100 * se:.1f})"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval of a binomial proportion (95% for z = 1.96)."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def read_episodes(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def per_start(rows: list[dict], rule: str) -> dict[str, list[int]]:
    """``{start_id: [successes, episodes]}`` in start order."""
    table = {}
    for row in sorted(rows, key=lambda r: (r["start_index"], r["repeat"])):
        cell = table.setdefault(row["start_id"], [0, 0])
        cell[0] += bool(row["outcomes"][rule]["success"])
        cell[1] += 1
    return table


def start_resampled_interval(rows: list[dict], rule: str, n_resamples: int = 10000, seed: int = 0) -> tuple[float, float]:
    """95% percentile interval of the success rate over resamples of the starts (with replacement)."""
    counts = np.array(list(per_start(rows, rule).values()), dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(counts), size=(n_resamples, len(counts)))
    rates = counts[picks, 0].sum(axis=1) / counts[picks, 1].sum(axis=1)
    low, high = np.percentile(rates, [2.5, 97.5])
    return float(low), float(high)


def summarize(rows: list[dict], rules: list[str] | None = None) -> list[str]:
    if not rows:
        raise ValueError("no episodes")
    hashes = sorted({row["config_hash"] for row in rows})
    if len(hashes) > 1:
        raise ValueError(f"episodes of {len(hashes)} configurations ({', '.join(hashes)}); report each separately")
    first = rows[0]
    config = first["config"]
    n_starts = len({row["start_id"] for row in rows})
    lines = [
        f"{config['task']}, starts {config['split']}: {len(rows)} episodes on {n_starts} starts, "
        f"horizon {config['horizon']}, config {hashes[0]}",
        "server: " + ", ".join(f"{key}={value}" for key, value in first["server"].items()),
    ]
    code = sorted({(row["git_commit"] or "unknown commit", row["git_dirty"]) for row in rows}, key=str)
    lines.append("code: " + "; ".join(commit + (" with local changes" if dirty else "") for commit, dirty in code))

    for name in rules or list(first["outcomes"]):
        if name not in first["outcomes"]:
            raise ValueError(f"{name} was not evaluated in these episodes (horizon {config['horizon']})")
        k = sum(bool(row["outcomes"][name]["success"]) for row in rows)
        low, high = wilson(k, len(rows))
        lines += [f"{name}: {RULES[name].description}", f"  {k_of_n(k, len(rows))}, Wilson 95% {100 * low:.1f}-{100 * high:.1f}%"]
        if first["metric"] == "coverage":
            window = RULES[name].window
            mean_max = float(np.mean([max(row["trace"][:window], default=0.0) for row in rows]))
            lines.append(f"  mean max coverage within {window} steps: {mean_max:.3f}")
        if len(rows) > n_starts:
            low, high = start_resampled_interval(rows, name)
            lines += [f"  95% interval resampling starts: {100 * low:.1f}-{100 * high:.1f}%", "  per start:"]
            lines += [f"    {start_id:<16} {k_s}/{n_s}" for start_id, (k_s, n_s) in per_start(rows, name).items()]
    return lines


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Summarize a per-episode evaluation file.")
    parser.add_argument("file")
    parser.add_argument("--rule", choices=sorted(RULES), default=None, help="report this rule only")
    args = parser.parse_args(argv)

    rows = read_episodes(args.file)
    if not rows:
        sys.exit(f"{args.file}: no episodes")
    rules = [args.rule] if args.rule else None
    print("\n".join(summarize(rows, rules)))


if __name__ == "__main__":
    main()
