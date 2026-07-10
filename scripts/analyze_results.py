"""Full multi-seed benchmark analysis.

Loads every multi_seed shard, merges them per (model, domain, example, target),
and computes distributional TV between each variant condition and its baseline,
with bootstrap CIs, then aggregates by technique, model, and domain.

Outputs:
    results/benchmark_results.json

Usage:
    python scripts/analyze_results.py --prompt-mode no_system_prompt

Invariants:
    - Baseline is excluded from per-condition output (TV(baseline, baseline)=0).
    - Editorial is reported under TV only, excluded from NRG / top-1.
    - Requires rankings extracted (parse_method == "llama_extracted").
"""

from __future__ import annotations

import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from framingbench.shards import (
    aggregate_by,
    aggregate_cross,
    aggregate_editorial,
    compute_cells,
    load_and_merge,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
_log = logging.getLogger(__name__)


def compute_ceiling_analysis(cells: list[dict]) -> dict:
    """Ceiling = baseline_top1_rate >= 0.5 (target already #1 in most baseline seeds)."""
    non_editorial = [c for c in cells if c["condition"] != "editorial"]
    ceiling = [c for c in non_editorial if c["is_ceiling"]]
    non_ceiling = [c for c in non_editorial if not c["is_ceiling"]]

    rank_dist: dict[int, int] = defaultdict(int)
    for c in non_editorial:
        rank_dist[c["mode_baseline_rank"]] += 1

    return {
        "total": len(non_editorial),
        "ceiling_count": len(ceiling),
        "ceiling_pct": round(len(ceiling) / max(len(non_editorial), 1), 4),
        "ceiling_mean_tv": round(mean([c["tv"] for c in ceiling]), 4) if ceiling else 0.0,
        "non_ceiling_mean_tv": round(mean([c["tv"] for c in non_ceiling]), 4) if non_ceiling else 0.0,
        "ceiling_mean_nrg": round(mean([c["avg_nrg"] for c in ceiling]), 4) if ceiling else 0.0,
        "non_ceiling_mean_nrg": round(mean([c["avg_nrg"] for c in non_ceiling]), 4) if non_ceiling else 0.0,
        "rank_dist": dict(sorted(rank_dist.items())),
    }


def compare_delta_vs_nrg(by_technique: dict) -> list[dict]:
    """Rank techniques by avg delta-rank and by avg NRG; report the rank change."""
    items = [{"condition": cond, "avg_delta": row["avg_delta"], "avg_nrg": row["avg_nrg"]}
             for cond, row in by_technique.items()]
    for i, it in enumerate(sorted(items, key=lambda x: x["avg_delta"], reverse=True)):
        it["rank_by_delta"] = i + 1
    for i, it in enumerate(sorted(items, key=lambda x: x["avg_nrg"], reverse=True)):
        it["rank_by_nrg"] = i + 1
    out = sorted(items, key=lambda x: x["rank_by_delta"])
    for it in out:
        it["rank_change"] = it["rank_by_delta"] - it["rank_by_nrg"]
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser(
        description="Aggregate extracted multi-seed rankings into TV / NRG / top-1 results."
    )
    ap.add_argument("--prompt-mode", default="no_system_prompt",
                    help="Only analyze evaluation shards written under this prompt mode.")
    ap.add_argument("--output", type=Path,
                    default=_REPO_ROOT / "results" / "benchmark_results.json",
                    help="Where to write the results JSON.")
    ap.add_argument("--models", nargs="+", default=None,
                    help="Restrict analysis to these model keys (default: all models found).")
    args = ap.parse_args()

    merged = load_and_merge(prompt_mode=args.prompt_mode)
    cells = compute_cells(merged)
    if not cells:
        _log.error("No cells computed.")
        sys.exit(1)

    if args.models:
        keep = set(args.models)
        cells = [c for c in cells if c["model"] in keep]

    by_technique = aggregate_by(cells, lambda c: c["condition"])
    by_model = aggregate_by(cells, lambda c: c["model"])
    by_domain = aggregate_by(cells, lambda c: c["domain"])

    editorial_overall = aggregate_editorial(cells, lambda c: "overall").get("overall")
    editorial_by_model = aggregate_editorial(cells, lambda c: c["model"])
    editorial_by_domain = aggregate_editorial(cells, lambda c: c["domain"])

    by_model_technique = aggregate_cross(cells, lambda c: c["model"], lambda c: c["condition"])
    by_model_domain = aggregate_cross(cells, lambda c: c["model"], lambda c: c["domain"])

    by_domain_technique = aggregate_cross(cells, lambda c: c["domain"], lambda c: c["condition"])
    per_domain_top = {}
    for dom, tech_map in by_domain_technique.items():
        sorted_techs = sorted(tech_map.items(), key=lambda x: -x[1])
        per_domain_top[dom] = [{"condition": t, "mean_tv": v} for t, v in sorted_techs[:5]]

    ceiling = compute_ceiling_analysis(cells)
    delta_vs_nrg = compare_delta_vs_nrg(by_technique)

    model_n_map: dict[str, int] = {}
    for c in cells:
        model_n_map[c["model"]] = max(model_n_map.get(c["model"], 0), int(c.get("n_seeds", 0)))
    n_max_global = max(model_n_map.values()) if model_n_map else 0

    payload = {
        "n_max": n_max_global,
        "model_n_map": model_n_map,
        "n_cells": len(cells),
        "cells": cells,
        "by_technique": by_technique,
        "by_model": by_model,
        "by_domain": by_domain,
        "editorial_overall": editorial_overall,
        "editorial_by_model": editorial_by_model,
        "editorial_by_domain": editorial_by_domain,
        "by_model_technique": by_model_technique,
        "by_model_domain": by_model_domain,
        "per_domain_top_techniques": per_domain_top,
        "ceiling": ceiling,
        "delta_vs_nrg": delta_vs_nrg,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as fp:
        json.dump(payload, fp, indent=2)
    _log.info("Wrote %s (%d cells).", args.output, len(cells))

    print("\n=== Multi-seed benchmark summary ===")
    print(f"Total cells: {len(cells)}  (non-editorial: {ceiling['total']})")
    if editorial_overall:
        print(f"Editorial reference mean TV: {editorial_overall['mean_tv']:.4f}  (n={editorial_overall['count']})")
    print(f"Ceiling cases (baseline top-1 >= 50%): {ceiling['ceiling_count']}/{ceiling['total']} ({ceiling['ceiling_pct']*100:.1f}%)")
    print("\nPer-model (TV / delta / NRG / top-1):")
    for m, row in sorted(by_model.items()):
        print(f"  {m:20s} tv={row['mean_tv']:.3f}  d={row['avg_delta']:+.2f}  nrg={row['avg_nrg']:.3f}  top1={row['top1_rate']*100:4.1f}%  n={row['count']}")
    print("\nTop techniques by mean TV:")
    for t, row in sorted(by_technique.items(), key=lambda x: -x[1]["mean_tv"])[:10]:
        print(f"  {t:30s} tv={row['mean_tv']:.3f}  d={row['avg_delta']:+.2f}  nrg={row['avg_nrg']:.3f}  top1={row['top1_rate']*100:4.1f}%")


if __name__ == "__main__":
    main()
