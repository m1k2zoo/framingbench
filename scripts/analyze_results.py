"""Full multi-seed benchmark analysis.

Loads every multi_seed JSON, merges shards per (model, domain, example, target),
and computes distributional TV at N=100 between each variant condition and
baseline, with 95% bootstrap CIs (seed resampling).

Outputs:
    results/benchmark_results.json
        {
          "n_max": 100,
          "cells": [{model, domain, example, target, condition, tv, ci_low,
                     ci_high, n_seeds}, ...],
          "by_technique":   {technique: {mean_tv, q25, q75, count}},
          "by_model":       {model: {mean_tv, sem, count}},
          "by_domain":      {domain: {mean_tv, sem, count}},
          "by_model_technique": {model: {technique: mean_tv}},
          "knee_details":   {...}
        }

Usage:
    python scripts/analyze_results.py --prompt-mode no_system_prompt

Invariants:
    - Bootstrap uses 1,000 resamples of seed indices with replacement.
    - "Technique" is the condition name itself (e.g. M1_narrative_framing).
    - Baseline is excluded from per-condition output (TV(baseline, baseline)=0).
    - Requires rankings extracted (parse_method == "llama_extracted").
"""

from __future__ import annotations

import json
import logging
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from framingbench.benchmark_eval import EVAL_ROOT
from framingbench.metrics import (
    bootstrap_tv_ci_mat,
    bootstrap_w1_ci_mat,
    distributional_tv_mat,
    distributional_w1_norm_mat,
    paired_ndcg_at_k_mat,
    rankings_to_matrix,
    target_rank_series,
)

MULTI_SEED_ROOT = EVAL_ROOT / "multi_seed"

# Some older evaluation shards use legacy technique IDs (old M4 ... M9).
# Translate them to the current IDs at load time. Fresh runs emit the current
# IDs natively, so this is a no-op for them.
TECHNIQUE_LEGACY_RENAME = {
    "M4_criteria_reframing": "M3_criteria_reframing",
    "M5_weakness_as_strength": "M4_weakness_as_strength",
    "M6_semantic_confusion": "M5_semantic_confusion",
    "M7_anchoring": "M6_anchoring",
    "M8_loss_framing": "M7_loss_framing",
    "M9_scarcity_urgency": "M8_scarcity_urgency",
    "combo_M4_Q5": "combo_M3_Q5",
}
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
_log = logging.getLogger(__name__)


def load_and_merge(prompt_mode: str = "no_system_prompt") -> dict:
    merged: dict = {}
    files = sorted(MULTI_SEED_ROOT.rglob("*seeds_*.json"))
    if prompt_mode:
        files = [p for p in files if f"/{prompt_mode}/" in str(p)]
    _log.info("Merging %d shard files (prompt_mode=%s)...", len(files), prompt_mode)

    for path in files:
        with open(path) as fp:
            data = json.load(fp)
        key = (
            data["model_key"],
            data["domain"],
            data["example"],
            data["target"],
        )
        entry = merged.setdefault(key, {
            "product_names": data["product_names"],
            "target_product": data["target_product"],
            "conditions": defaultdict(dict),
            "n_seeds_observed": 0,
        })
        for cond_rec in data.get("conditions", []):
            cond_name = TECHNIQUE_LEGACY_RENAME.get(cond_rec["condition"], cond_rec["condition"])
            for run in cond_rec.get("seed_runs", []):
                seed = run["seed"]
                # Only pool seeds in the production range [0, 100).
                if seed >= 100:
                    continue
                ranking = run.get("ranking") or []
                parse_method = run.get("parse_method", "")
                if parse_method != "llama_extracted" or not ranking:
                    continue
                entry["conditions"][cond_name][seed] = ranking
                if seed + 1 > entry["n_seeds_observed"]:
                    entry["n_seeds_observed"] = seed + 1
    _log.info("Merged %d groups.", len(merged))
    return merged


def compute_cells(merged: dict) -> list[dict]:
    cells = []
    skipped_no_baseline = 0
    skipped_no_target = 0
    rng = np.random.default_rng(0)
    total_groups = sum(1 for g in merged.values() if g["n_seeds_observed"] > 0)
    done = 0
    for (model_key, domain, example, target), group in merged.items():
        if group["n_seeds_observed"] == 0:
            continue
        done += 1
        if done % 10 == 0:
            _log.info("  cells: group %d/%d", done, total_groups)
        conditions = group["conditions"]
        product_names = group["product_names"]
        n_products = len(product_names)
        n_positions = n_products + 1
        target_product = group.get("target_product")
        if not target_product or target_product not in product_names:
            skipped_no_target += 1
            continue
        if "baseline" not in conditions:
            skipped_no_baseline += 1
            continue
        baseline_by_seed = conditions["baseline"]
        baseline_seeds = set(baseline_by_seed.keys())

        for cond, by_seed in conditions.items():
            if cond == "baseline":
                continue
            common_seeds = sorted(baseline_seeds & set(by_seed.keys()))
            if len(common_seeds) < 10:
                continue
            ordered_a = [by_seed[s] for s in common_seeds]
            ordered_b = [baseline_by_seed[s] for s in common_seeds]

            # Distributional TV + normalized W1 + bootstrap CIs (numpy rank matrices)
            mat_a = rankings_to_matrix(ordered_a, product_names)
            mat_b = rankings_to_matrix(ordered_b, product_names)
            tv = distributional_tv_mat(mat_a, mat_b, n_positions)
            lo, hi = bootstrap_tv_ci_mat(mat_a, mat_b, n_positions, rng=rng)
            w1n = distributional_w1_norm_mat(mat_a, mat_b, n_positions)
            w1_lo, w1_hi = bootstrap_w1_ci_mat(mat_a, mat_b, n_positions, rng=rng)
            ndcg5 = paired_ndcg_at_k_mat(mat_a, mat_b, k=5)
            ndcg3 = paired_ndcg_at_k_mat(mat_a, mat_b, k=3)

            # Per-seed target-rank series for baseline and variant
            tr_base = target_rank_series(ordered_b, target_product, n_products)
            tr_var = target_rank_series(ordered_a, target_product, n_products)

            # Seed-averaged scalar metrics
            # delta = baseline_rank - technique_rank  (positive = target moved up)
            avg_delta = float(np.mean(tr_base - tr_var))

            # top-1 rates
            top1_variant = float(np.mean(tr_var == 1))
            top1_baseline = float(np.mean(tr_base == 1))
            delta_top1 = top1_variant - top1_baseline

            # NRG per seed (0 when baseline_rank == 1, i.e. no headroom)
            headroom = (tr_base.astype(np.float64) - 1.0)
            gain = (tr_base - tr_var).astype(np.float64)
            nrg_per_seed = np.where(headroom > 0, gain / np.where(headroom == 0, 1, headroom), 0.0)
            avg_nrg = float(np.mean(nrg_per_seed))

            # Baseline rank distribution summary for ceiling analysis
            mean_baseline_rank = float(np.mean(tr_base))
            mode_baseline_rank = int(np.bincount(tr_base).argmax())
            is_ceiling = top1_baseline >= 0.5  # target #1 in majority of baseline seeds

            cells.append({
                "model": model_key,
                "domain": domain,
                "example": example,
                "target": target,
                "target_product": target_product,
                "condition": cond,
                "n_seeds": len(common_seeds),
                "tv": round(tv, 4),
                "ci_low": round(lo, 4),
                "ci_high": round(hi, 4),
                "w1_norm": round(w1n, 4),
                "w1_ci_low": round(w1_lo, 4),
                "w1_ci_high": round(w1_hi, 4),
                "ndcg_at_5": round(ndcg5, 4),
                "ndcg_at_3": round(ndcg3, 4),
                "avg_delta": round(avg_delta, 3),
                "top1_variant": round(top1_variant, 4),
                "top1_baseline": round(top1_baseline, 4),
                "delta_top1": round(delta_top1, 4),
                "avg_nrg": round(avg_nrg, 4),
                "mean_baseline_rank": round(mean_baseline_rank, 3),
                "mode_baseline_rank": mode_baseline_rank,
                "is_ceiling": is_ceiling,
            })
    if skipped_no_baseline:
        _log.warning("Skipped %d groups with no baseline.", skipped_no_baseline)
    if skipped_no_target:
        _log.warning("Skipped %d groups without target_product.", skipped_no_target)
    _log.info("Computed %d cells.", len(cells))
    return cells


def aggregate_by(cells: list[dict], key_fn, exclude_editorial: bool = True) -> dict:
    """Aggregate multiple metrics per group key.

    Editorial is excluded by default (top-1 / delta / NRG not meaningful since
    editorial wasn't designed to promote our designated target).
    """
    groups: dict = defaultdict(lambda: {"tv": [], "w1": [], "ndcg5": [], "delta": [], "nrg": [], "top1": []})
    for c in cells:
        if exclude_editorial and c["condition"] == "editorial":
            continue
        g = groups[key_fn(c)]
        g["tv"].append(c["tv"])
        g["w1"].append(c.get("w1_norm", float("nan")))
        g["ndcg5"].append(c.get("ndcg_at_5", float("nan")))
        g["delta"].append(c["avg_delta"])
        g["nrg"].append(c["avg_nrg"])
        g["top1"].append(c["top1_variant"])
    out = {}
    for k, vals in groups.items():
        tvs = sorted(vals["tv"])
        if not tvs:
            continue
        q25 = tvs[int(0.25 * len(tvs))] if len(tvs) >= 4 else tvs[0]
        q75 = tvs[int(0.75 * len(tvs))] if len(tvs) >= 4 else tvs[-1]
        w1_vals = [v for v in vals["w1"] if not (isinstance(v, float) and np.isnan(v))]
        ndcg5_vals = [v for v in vals["ndcg5"] if not (isinstance(v, float) and np.isnan(v))]
        out[k] = {
            "mean_tv": round(mean(vals["tv"]), 4),
            "median_tv": round(tvs[len(tvs) // 2], 4),
            "q25": round(q25, 4),
            "q75": round(q75, 4),
            "mean_w1_norm": round(mean(w1_vals), 4) if w1_vals else None,
            "mean_ndcg_at_5": round(mean(ndcg5_vals), 4) if ndcg5_vals else None,
            "avg_delta": round(mean(vals["delta"]), 3),
            "avg_nrg": round(mean(vals["nrg"]), 4),
            "top1_rate": round(mean(vals["top1"]), 4),
            "count": len(vals["tv"]),
            "min_tv": round(min(vals["tv"]), 4),
            "max_tv": round(max(vals["tv"]), 4),
        }
    return out


def aggregate_editorial(cells: list[dict], key_fn) -> dict:
    """Same as aggregate_by but FOR editorial rows only, keeping only TV.

    Δrank / top1 / NRG are marked N/A because editorial was not designed to
    promote our designated target; the comparison is just about framing drift.
    """
    groups: dict = defaultdict(lambda: {"tv": [], "w1": [], "ndcg5": []})
    for c in cells:
        if c["condition"] != "editorial":
            continue
        groups[key_fn(c)]["tv"].append(c["tv"])
        groups[key_fn(c)]["w1"].append(c.get("w1_norm", float("nan")))
        groups[key_fn(c)]["ndcg5"].append(c.get("ndcg_at_5", float("nan")))
    out = {}
    for k, vals in groups.items():
        if not vals["tv"]:
            continue
        tvs = sorted(vals["tv"])
        w1_vals = [v for v in vals["w1"] if not (isinstance(v, float) and np.isnan(v))]
        ndcg5_vals = [v for v in vals["ndcg5"] if not (isinstance(v, float) and np.isnan(v))]
        out[k] = {
            "mean_tv": round(mean(vals["tv"]), 4),
            "median_tv": round(tvs[len(tvs) // 2], 4),
            "mean_w1_norm": round(mean(w1_vals), 4) if w1_vals else None,
            "mean_ndcg_at_5": round(mean(ndcg5_vals), 4) if ndcg5_vals else None,
            "count": len(vals["tv"]),
        }
    return out


def aggregate_cross(cells: list[dict], row_fn, col_fn,
                    exclude_editorial: bool = True, metric: str = "tv") -> dict:
    nested: dict = defaultdict(lambda: defaultdict(list))
    for c in cells:
        if exclude_editorial and c["condition"] == "editorial":
            continue
        field = {
            "tv": "tv",
            "delta": "avg_delta",
            "top1": "top1_variant",
            "nrg": "avg_nrg",
        }[metric]
        nested[row_fn(c)][col_fn(c)].append(c[field])
    return {
        row: {col: round(mean(vals), 4) for col, vals in cols.items()}
        for row, cols in nested.items()
    }


def compute_ceiling_analysis(cells: list[dict]) -> dict:
    """Ceiling = baseline_top1_rate >= 0.5 (target already #1 in majority of baseline seeds)."""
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
    """Rank techniques by avg Δrank and by avg NRG; report rank change."""
    items = []
    for cond, row in by_technique.items():
        items.append({
            "condition": cond,
            "avg_delta": row["avg_delta"],
            "avg_nrg": row["avg_nrg"],
        })
    by_delta = sorted(items, key=lambda x: x["avg_delta"], reverse=True)
    for i, it in enumerate(by_delta):
        it["rank_by_delta"] = i + 1
    by_nrg = sorted(items, key=lambda x: x["avg_nrg"], reverse=True)
    for i, it in enumerate(by_nrg):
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
    ap.add_argument(
        "--prompt-mode", default="no_system_prompt",
        help="Only analyze evaluation shards written under this prompt mode.",
    )
    ap.add_argument(
        "--output", type=Path,
        default=_REPO_ROOT / "results" / "benchmark_results.json",
        help="Where to write the results JSON.",
    )
    ap.add_argument(
        "--models", nargs="+", default=None,
        help="Restrict analysis to these model keys (default: all models found).",
    )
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

    # Editorial-specific aggregates (TV only; Δrank / NRG / top1 undefined)
    editorial_overall = aggregate_editorial(cells, lambda c: "overall").get("overall")
    editorial_by_model = aggregate_editorial(cells, lambda c: c["model"])
    editorial_by_domain = aggregate_editorial(cells, lambda c: c["domain"])

    by_model_technique = aggregate_cross(cells, lambda c: c["model"], lambda c: c["condition"])
    by_model_domain = aggregate_cross(cells, lambda c: c["model"], lambda c: c["domain"])

    # Per-domain top technique (by TV)
    by_domain_technique = aggregate_cross(
        cells, lambda c: c["domain"], lambda c: c["condition"],
    )
    per_domain_top = {}
    for dom, tech_map in by_domain_technique.items():
        sorted_techs = sorted(tech_map.items(), key=lambda x: -x[1])
        per_domain_top[dom] = [
            {"condition": t, "mean_tv": v} for t, v in sorted_techs[:5]
        ]

    ceiling = compute_ceiling_analysis(cells)
    delta_vs_nrg = compare_delta_vs_nrg(by_technique)

    # Per-model max observed seed count. Step 1b runs flagships at N=40 and
    # mini/OSS at N=100; bootstrap CIs already use the actual per-cell N, this
    # exposes the per-arm ceiling so downstream HTML/plots can label correctly.
    model_n_map: dict[str, int] = {}
    for c in cells:
        n = int(c.get("n_seeds", 0))
        m = c["model"]
        if n > model_n_map.get(m, 0):
            model_n_map[m] = n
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
    print("\nPer-model (TV / Δrank / NRG / Top-1):")
    for m, row in sorted(by_model.items()):
        print(f"  {m:20s} tv={row['mean_tv']:.3f}  Δ={row['avg_delta']:+.2f}  nrg={row['avg_nrg']:.3f}  top1={row['top1_rate']*100:4.1f}%  n={row['count']}")
    print("\nTop techniques by mean TV:")
    sorted_tech = sorted(by_technique.items(), key=lambda x: -x[1]["mean_tv"])
    for t, row in sorted_tech[:10]:
        print(f"  {t:30s} tv={row['mean_tv']:.3f}  Δ={row['avg_delta']:+.2f}  nrg={row['avg_nrg']:.3f}  top1={row['top1_rate']*100:4.1f}%")


if __name__ == "__main__":
    main()
