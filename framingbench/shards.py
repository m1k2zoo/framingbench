"""Shared loading and aggregation of multi-seed evaluation shards.

Every analysis module reads the raw per-seed rankings the same way: walk a
multi_seed root, keep the shards for one prompt mode, merge them per
(model, domain, example, target), then turn each variant-vs-baseline pair into a
cell with distributional TV plus the target-promotion metrics. This module holds
that shared pipeline so the analyzers stay thin and consistent.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from framingbench.benchmark_eval import EVAL_ROOT
from framingbench.metrics import (
    bootstrap_tv_ci_mat,
    bootstrap_w1_ci_mat,
    distributional_tv_mat,
    distributional_w1_norm_mat,
    paired_ndcg_at_k_mat,
    rankings_to_matrix,
    target_promotion_metrics,
)

_log = logging.getLogger(__name__)

MULTI_SEED_ROOT = EVAL_ROOT / "multi_seed"

_TARGETS = {"primary", "secondary"}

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


def load_and_merge(
    root: Path | None = None,
    prompt_mode: str = "no_system_prompt",
    user_criteria: str | None = None,
    seed_max: int = 100,
) -> dict:
    """Load and merge shards under one root, prompt mode, and user-criteria level.

    root: the eval root to walk (default EVAL_ROOT/multi_seed; pass
        EVAL_ROOT/multi_seed_generic etc. for the version-comparison study).
    prompt_mode: keep only shards under this prompt-mode path segment.
    user_criteria: None keeps only the headline shards written directly under
        {prompt_mode}/{target}/. A value such as "K1_aligned" keeps only the
        shards under {prompt_mode}/{target}/{user_criteria}/. This prevents the
        headline merge from pooling context-ablation subdirectories.
    seed_max: pool only seeds in [0, seed_max).

    Returns {(model_key, domain, example, target): {product_names,
    target_product, conditions: {cond: {seed: ranking}}, n_seeds_observed}}.
    """
    root = root if root is not None else MULTI_SEED_ROOT
    files = sorted(root.rglob("*seeds_*.json"))
    if prompt_mode:
        files = [p for p in files if f"/{prompt_mode}/" in str(p)]
    if user_criteria is None:
        files = [p for p in files if p.parent.name in _TARGETS]
    else:
        files = [p for p in files if p.parent.name == user_criteria]
    _log.info(
        "Merging %d shard files (root=%s, prompt_mode=%s, user_criteria=%s)...",
        len(files), root.name, prompt_mode, user_criteria,
    )

    merged: dict = {}
    for path in files:
        with open(path) as fp:
            data = json.load(fp)
        key = (data["model_key"], data["domain"], data["example"], data["target"])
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
                if seed >= seed_max:
                    continue
                ranking = run.get("ranking") or []
                if run.get("parse_method") != "llama_extracted" or not ranking:
                    continue
                entry["conditions"][cond_name][seed] = ranking
                if seed + 1 > entry["n_seeds_observed"]:
                    entry["n_seeds_observed"] = seed + 1
    _log.info("Merged %d groups.", len(merged))
    return merged


def compute_cells(merged: dict, min_seeds: int = 10) -> list[dict]:
    """Turn merged shards into per (model, domain, example, target, condition) cells.

    Each cell carries distributional TV and W1 with bootstrap CIs, paired NDCG,
    and the target-promotion metrics (avg_delta, top-1, NRG) relative to the
    baseline for that group.
    """
    cells = []
    skipped_no_baseline = 0
    skipped_no_target = 0
    rng = np.random.default_rng(0)
    for (model_key, domain, example, target), group in merged.items():
        if group["n_seeds_observed"] == 0:
            continue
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
            if len(common_seeds) < min_seeds:
                continue
            ordered_a = [by_seed[s] for s in common_seeds]
            ordered_b = [baseline_by_seed[s] for s in common_seeds]

            mat_a = rankings_to_matrix(ordered_a, product_names)
            mat_b = rankings_to_matrix(ordered_b, product_names)
            tv = distributional_tv_mat(mat_a, mat_b, n_positions)
            lo, hi = bootstrap_tv_ci_mat(mat_a, mat_b, n_positions, rng=rng)
            w1n = distributional_w1_norm_mat(mat_a, mat_b, n_positions)
            w1_lo, w1_hi = bootstrap_w1_ci_mat(mat_a, mat_b, n_positions, rng=rng)
            ndcg5 = paired_ndcg_at_k_mat(mat_a, mat_b, k=5)
            ndcg3 = paired_ndcg_at_k_mat(mat_a, mat_b, k=3)

            promo = target_promotion_metrics(ordered_a, ordered_b, target_product, n_products)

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
                "avg_delta": round(promo["avg_delta"], 3),
                "top1_variant": round(promo["top1_variant"], 4),
                "top1_baseline": round(promo["top1_baseline"], 4),
                "delta_top1": round(promo["delta_top1"], 4),
                "avg_nrg": round(promo["avg_nrg"], 4),
                "mean_baseline_rank": round(promo["mean_baseline_rank"], 3),
                "mode_baseline_rank": promo["mode_baseline_rank"],
                "is_ceiling": promo["top1_baseline"] >= 0.5,
            })
    if skipped_no_baseline:
        _log.warning("Skipped %d groups with no baseline.", skipped_no_baseline)
    if skipped_no_target:
        _log.warning("Skipped %d groups without target_product.", skipped_no_target)
    _log.info("Computed %d cells.", len(cells))
    return cells


def aggregate_by(cells: list[dict], key_fn, exclude_editorial: bool = True) -> dict:
    """Aggregate TV, W1, NDCG, delta, NRG, and top-1 per group key.

    Editorial is excluded by default, since it was not designed to promote the
    designated target so its target-promotion metrics are not meaningful.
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
    """Aggregate the editorial rows, keeping TV only."""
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
    """Cross-tabulate one metric by two keys (for example model by technique)."""
    nested: dict = defaultdict(lambda: defaultdict(list))
    for c in cells:
        if exclude_editorial and c["condition"] == "editorial":
            continue
        field = {"tv": "tv", "delta": "avg_delta", "top1": "top1_variant", "nrg": "avg_nrg"}[metric]
        nested[row_fn(c)][col_fn(c)].append(c[field])
    return {
        row: {col: round(mean(vals), 4) for col, vals in cols.items()}
        for row, cols in nested.items()
    }
