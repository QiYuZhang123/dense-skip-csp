"""Report paired Top-1 percentage-point differences from evaluate.py outputs."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics

from scipy.stats import t as student_t


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", nargs="+", type=Path, required=True,
                        help="one JSON result per seed, ordered by seed")
    parser.add_argument("--dense", nargs="+", type=Path, required=True,
                        help="matching DS-CSP JSON results, same seed order")
    args = parser.parse_args()
    if len(args.baseline) != len(args.dense) or len(args.baseline) < 2:
        parser.error("supply the same number (at least two) of paired results")
    base = [json.loads(path.read_text(encoding="utf-8")) for path in args.baseline]
    dense = [json.loads(path.read_text(encoding="utf-8")) for path in args.dense]
    for a, b in zip(base, dense):
        for key in ("host", "precision", "batch_size", "total"):
            if a[key] != b[key]:
                parser.error(f"paired files differ in {key}: {a[key]} vs {b[key]}")
        if a["gates_off"] or a["stage_off"] is not None or a["gate_off"] is not None:
            parser.error("baseline result has a gate intervention")
        if b["gates_off"] or b["stage_off"] is not None or b["gate_off"] is not None:
            parser.error("dense result has a gate intervention")
    effects = [100 * (b["correct"] - a["correct"]) / a["total"]
               for a, b in zip(base, dense)]
    n = len(effects)
    mean = statistics.mean(effects)
    sd = statistics.stdev(effects)
    half = student_t.ppf(.975, n - 1) * sd / math.sqrt(n)
    print(json.dumps({"n_pairs": n, "per_seed_pp": effects,
                      "mean_pp": mean, "sample_sd_pp": sd,
                      "ci95_pp": [mean - half, mean + half],
                      "host": base[0]["host"], "precision": base[0]["precision"],
                      "batch_size": base[0]["batch_size"]}, indent=2))


if __name__ == "__main__":
    main()
