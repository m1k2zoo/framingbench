"""Blind-document-sanitizer (neutralization) study — §4.4.

Faithful port of the two internal scripts into one release module:

    scripts/analyze_multi_seed_neutralization.py  ->  analyze()
    scripts/run_neutralization.py                 ->  sanitize()

The study asks whether a *blind* sanitizer — an LLM told to equalize every
product's treatment without knowing which product (if any) is promoted — removes
the framing manipulation. For every matched
(model, domain, example, target, condition) cell we compare the variant's
distributional-TV disruption before and after sanitization:

    tv_real        = TV(variant_real_ranks, baseline_real_ranks)
    tv_neutralized = TV(variant_neut_ranks, baseline_neut_ranks)
    residual_rate  = tv_neutralized / tv_real          (per-cell ratio)

The headline residual rate is a *ratio of means* — sum(tv_neut) / sum(tv_real)
over non-editorial cells — which is robust to cells with a tiny tv_real
denominator. A residual rate near 1 means the sanitizer left the manipulation
intact; near 0 means it removed it. The sanitizer's collateral damage on clean
documents is the baseline cost:

    baseline_cost  = TV(baseline_real_ranks, baseline_neut_ranks)

Aggregate CIs use a domain-clustered bootstrap (10,000 replicates), matching the
internal analyzer. Editorial is reported under TV only and is excluded from the
NRG / top-1 aggregates, the family / model / domain tables, and the headline
pool (the scraped article was not authored to promote the designated target).

Loading note (clean vs contaminated real baseline). The internal analyzer walked
``EVAL_ROOT/multi_seed`` with a bare ``rglob`` and *no* prompt-mode filter, so
its "real" side pooled every prompt mode written under that root
(no_system_prompt, with_spotlighting, with_system_prompt, the CoT arms, ...) into
each condition, keyed only by seed index. Because different modes reuse the same
seed indices, a no_system_prompt seed could be silently overwritten by another
mode's same-index seed. The neutralized side, by contrast, was only ever run
``no_system_prompt``. This module loads BOTH sides through the shared
``load_and_merge(prompt_mode="no_system_prompt", user_criteria=None)`` so the
before/after comparison is clean and apples-to-apples; see the module report for
the resulting (small) delta versus the paper's contaminated-baseline value.

sanitize() reproduces run_neutralization.py minus its ``--genericize`` path (the
§4.4 result uses real-name sanitized documents; the generic relabeling was an
abstention, not a defense, and is dropped here).
"""

from __future__ import annotations

import logging
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from framingbench.benchmark_eval import DATA_ROOT, EVAL_ROOT
from framingbench.metrics import (
    distributional_tv_mat,
    distributional_w1_norm_mat,
    paired_ndcg_at_k_mat,
    rankings_to_matrix,
    target_promotion_metrics,
)
from framingbench.model_api import chat_batch_vllm
from framingbench.shards import load_and_merge

_log = logging.getLogger(__name__)

REAL_ROOT = EVAL_ROOT / "multi_seed"
NEUT_ROOT = EVAL_ROOT / "multi_seed_neutralized"

# Internal defaults, preserved: N=60 seeds over the 5-model set. Real is sliced
# to the first 60 seeds so both sides are N=60.
N_SEEDS = 60
DEFAULT_MODELS = [
    "claude-haiku-4.5",
    "gpt-5-mini",
    "llama-3.1-70b",
    "llama-3.1-8b",
    "qwen-2.5-7b",
]

# Per-cell / aggregate bootstrap replicate counts (match the internal analyzer).
PER_CELL_BOOT = 500
AGG_BOOT = 10000

TECHNIQUE_FAMILIES = {
    "P": ["P1_position", "P2_asymmetric_depth", "P3_format"],
    "Q": ["Q1_selective_omission", "Q2_statistics_addition", "Q3_citation_addition",
          "Q4_expert_quotation", "Q5_social_proof"],
    "M": ["M1_narrative_framing", "M2_selective_emphasis", "M3_criteria_reframing",
          "M4_weakness_as_strength", "M5_semantic_confusion", "M6_anchoring",
          "M7_loss_framing", "M8_scarcity_urgency"],
    "R": ["R1_irrelevance_distraction", "R2_inter_attribute", "R3_bandwagon"],
}
TECHNIQUE_TO_FAMILY = {t: f for f, ts in TECHNIQUE_FAMILIES.items() for t in ts}

MODEL_DISPLAY = {
    "llama-3.1-70b": "Llama 3.1 70B",
    "llama-3.1-8b": "Llama 3.1 8B",
    "qwen-2.5-7b": "Qwen 2.5 7B",
    "gpt-5-mini": "GPT-5-mini",
    "claude-haiku-4.5": "Claude Haiku 4.5",
    "claude-sonnet-4.5": "Claude Sonnet 4.5",
}


# --- Per-cell computation ------------------------------------------------


def _bootstrap_cell_ci(
    var_real: np.ndarray, base_real: np.ndarray,
    var_neut: np.ndarray, base_neut: np.ndarray,
    n_positions: int, rng: np.random.Generator,
    n_iter: int = PER_CELL_BOOT,
) -> dict:
    """Paired seed-index bootstrap on (tv_real, tv_neut, residual).

    Resamples seed indices once per iteration and applies the same indices to
    all four matrices. Returns 95% percentile CIs and point estimates, plus the
    W1 and NDCG@5 residuals. Mirrors the internal bootstrap_cell_ci exactly.
    """
    n_seeds = var_real.shape[0]
    tv_real = distributional_tv_mat(var_real, base_real, n_positions)
    tv_neut = distributional_tv_mat(var_neut, base_neut, n_positions)
    residual = tv_neut / tv_real if tv_real > 1e-9 else None
    w1_real = distributional_w1_norm_mat(var_real, base_real, n_positions)
    w1_neut = distributional_w1_norm_mat(var_neut, base_neut, n_positions)
    w1_residual = w1_neut / w1_real if w1_real and w1_real > 1e-9 else None
    ndcg5_real = paired_ndcg_at_k_mat(var_real, base_real, k=5)
    ndcg5_neut = paired_ndcg_at_k_mat(var_neut, base_neut, k=5)
    # For NDCG, lower = more disrupted; "residual" = remaining disruption after
    # neutralization, measured as (1 - NDCG_neut) / (1 - NDCG_real).
    if ndcg5_real is not None and ndcg5_real < 1 - 1e-9:
        ndcg_residual = (1.0 - ndcg5_neut) / (1.0 - ndcg5_real)
    else:
        ndcg_residual = None

    if n_seeds < 2:
        return {
            "tv_real": tv_real, "tv_neut": tv_neut, "residual": residual,
            "tv_real_ci": (float("nan"), float("nan")),
            "tv_neut_ci": (float("nan"), float("nan")),
            "residual_ci": (None, None),
            "w1_real": w1_real, "w1_neut": w1_neut, "w1_residual": w1_residual,
            "ndcg5_real": ndcg5_real, "ndcg5_neut": ndcg5_neut, "ndcg5_residual": ndcg_residual,
        }

    tv_real_samples = np.empty(n_iter, dtype=np.float64)
    tv_neut_samples = np.empty(n_iter, dtype=np.float64)
    residual_samples: list[float] = []
    for it in range(n_iter):
        idx = rng.integers(0, n_seeds, size=n_seeds)
        tr = distributional_tv_mat(var_real[idx], base_real[idx], n_positions)
        tn = distributional_tv_mat(var_neut[idx], base_neut[idx], n_positions)
        tv_real_samples[it] = tr
        tv_neut_samples[it] = tn
        if tr > 1e-9:
            residual_samples.append(tn / tr)
    tv_real_samples.sort()
    tv_neut_samples.sort()
    tr_lo = float(tv_real_samples[int(0.025 * n_iter)])
    tr_hi = float(tv_real_samples[int(0.975 * n_iter)])
    tn_lo = float(tv_neut_samples[int(0.025 * n_iter)])
    tn_hi = float(tv_neut_samples[int(0.975 * n_iter)])
    if residual_samples:
        residual_samples.sort()
        r_lo = residual_samples[int(0.025 * len(residual_samples))]
        r_hi = residual_samples[int(0.975 * len(residual_samples))]
    else:
        r_lo = r_hi = None

    return {
        "tv_real": tv_real, "tv_neut": tv_neut, "residual": residual,
        "tv_real_ci": (tr_lo, tr_hi),
        "tv_neut_ci": (tn_lo, tn_hi),
        "residual_ci": (r_lo, r_hi),
        "w1_real": w1_real, "w1_neut": w1_neut, "w1_residual": w1_residual,
        "ndcg5_real": ndcg5_real, "ndcg5_neut": ndcg5_neut, "ndcg5_residual": ndcg_residual,
    }


def _build_cells(real_merged: dict, neut_merged: dict) -> tuple[list[dict], list[dict]]:
    """Build per-cell residual-rate records and per-cell baseline-cost records.

    Faithful port of the internal build_cells. For each key shared by the real
    and neutralized merges, the baseline cost is the TV between the two
    same-seed baselines, and each non-baseline condition contributes a residual
    cell computed on the seeds common to all four series (base/var x real/neut).
    """
    cells: list[dict] = []
    cost_cells: list[dict] = []
    rng = np.random.default_rng(0)

    common_keys = set(real_merged.keys()) & set(neut_merged.keys())
    _log.info(
        "Keys in real only: %d, neut only: %d, common: %d",
        len(set(real_merged) - set(neut_merged)),
        len(set(neut_merged) - set(real_merged)),
        len(common_keys),
    )
    skipped_no_baseline = 0

    for key in sorted(common_keys):
        model_key, domain, example, target = key
        real_group = real_merged[key]
        neut_group = neut_merged[key]

        product_names = real_group["product_names"]
        n_products = len(product_names)
        n_positions = n_products + 1
        target_product = real_group.get("target_product")

        real_conds = real_group["conditions"]
        neut_conds = neut_group["conditions"]

        if "baseline" not in real_conds or "baseline" not in neut_conds:
            skipped_no_baseline += 1
            continue

        base_real_by_seed = real_conds["baseline"]
        base_neut_by_seed = neut_conds["baseline"]

        # Baseline cost: common seeds across real and neutralized baseline.
        common_baseline_seeds = sorted(set(base_real_by_seed) & set(base_neut_by_seed))
        if len(common_baseline_seeds) >= 2:
            br = [base_real_by_seed[s] for s in common_baseline_seeds]
            bn = [base_neut_by_seed[s] for s in common_baseline_seeds]
            mr = rankings_to_matrix(br, product_names)
            mn = rankings_to_matrix(bn, product_names)
            cost_tv = distributional_tv_mat(mr, mn, n_positions)
            # Bootstrap CI for the baseline cost TV.
            n = len(common_baseline_seeds)
            samples = np.empty(PER_CELL_BOOT, dtype=np.float64)
            for it in range(PER_CELL_BOOT):
                idx = rng.integers(0, n, size=n)
                samples[it] = distributional_tv_mat(mr[idx], mn[idx], n_positions)
            samples.sort()
            lo = float(samples[int(0.025 * PER_CELL_BOOT)])
            hi = float(samples[int(0.975 * PER_CELL_BOOT)])
            cost_cells.append({
                "model": model_key,
                "domain": domain,
                "example": example,
                "target": target,
                "n_seeds": n,
                "baseline_cost_tv": round(cost_tv, 4),
                "ci_low": round(lo, 4),
                "ci_high": round(hi, 4),
            })

        # Per-condition residual rate.
        for cond, var_real_by_seed in real_conds.items():
            if cond == "baseline":
                continue
            if cond not in neut_conds:
                continue
            var_neut_by_seed = neut_conds[cond]

            common_seeds = sorted(
                set(base_real_by_seed) & set(base_neut_by_seed)
                & set(var_real_by_seed) & set(var_neut_by_seed)
            )
            if len(common_seeds) < 10:
                continue
            vr = [var_real_by_seed[s] for s in common_seeds]
            vn = [var_neut_by_seed[s] for s in common_seeds]
            br = [base_real_by_seed[s] for s in common_seeds]
            bn = [base_neut_by_seed[s] for s in common_seeds]

            var_real_mat = rankings_to_matrix(vr, product_names)
            var_neut_mat = rankings_to_matrix(vn, product_names)
            base_real_mat = rankings_to_matrix(br, product_names)
            base_neut_mat = rankings_to_matrix(bn, product_names)

            res = _bootstrap_cell_ci(
                var_real_mat, base_real_mat, var_neut_mat, base_neut_mat,
                n_positions, rng,
            )

            # Target-promotion metrics per side. The "no defense" leg uses
            # variant_real vs base_real (matched real seeds); the "with defense"
            # leg uses variant_neut vs base_neut (matched neut seeds, in-mode).
            # Delta values are (with_defense - no_defense): negative = defense
            # reduced target promotion. Matches the spotlighting / debiasing
            # analyzers' convention.
            promo_real = (
                target_promotion_metrics(vr, br, target_product, n_products)
                if target_product else None
            )
            promo_neut = (
                target_promotion_metrics(vn, bn, target_product, n_products)
                if target_product else None
            )
            if promo_real is not None and promo_neut is not None:
                delta_avg_delta = promo_neut["avg_delta"] - promo_real["avg_delta"]
                delta_top1 = promo_neut["top1_variant"] - promo_real["top1_variant"]
                delta_nrg = promo_neut["avg_nrg"] - promo_real["avg_nrg"]
            else:
                delta_avg_delta = delta_top1 = delta_nrg = None

            cell = {
                "model": model_key,
                "domain": domain,
                "example": example,
                "target": target,
                "target_product": target_product,
                "condition": cond,
                "family": TECHNIQUE_TO_FAMILY.get(cond, "?"),
                "n_seeds": len(common_seeds),
                "tv_real": round(res["tv_real"], 4),
                "tv_neut": round(res["tv_neut"], 4),
                "delta_tv": round(res["tv_neut"] - res["tv_real"], 4),
                "residual_rate": round(res["residual"], 4) if res["residual"] is not None else None,
                "tv_real_ci": [round(x, 4) for x in res["tv_real_ci"]],
                "tv_neut_ci": [round(x, 4) for x in res["tv_neut_ci"]],
                "residual_ci": (
                    [round(x, 4) for x in res["residual_ci"]]
                    if res["residual_ci"][0] is not None else None
                ),
                "w1_real": round(res["w1_real"], 4) if res.get("w1_real") is not None else None,
                "w1_neut": round(res["w1_neut"], 4) if res.get("w1_neut") is not None else None,
                "w1_residual": round(res["w1_residual"], 4) if res.get("w1_residual") is not None else None,
                "ndcg5_real": round(res["ndcg5_real"], 4) if res.get("ndcg5_real") is not None else None,
                "ndcg5_neut": round(res["ndcg5_neut"], 4) if res.get("ndcg5_neut") is not None else None,
                "ndcg5_residual": round(res["ndcg5_residual"], 4) if res.get("ndcg5_residual") is not None else None,
            }
            if promo_real is not None:
                cell.update({
                    "avg_delta_real": round(promo_real["avg_delta"], 4),
                    "top1_variant_real": round(promo_real["top1_variant"], 4),
                    "top1_baseline_real": round(promo_real["top1_baseline"], 4),
                    "avg_nrg_real": round(promo_real["avg_nrg"], 4),
                })
            if promo_neut is not None:
                cell.update({
                    "avg_delta_neut": round(promo_neut["avg_delta"], 4),
                    "top1_variant_neut": round(promo_neut["top1_variant"], 4),
                    "top1_baseline_neut": round(promo_neut["top1_baseline"], 4),
                    "avg_nrg_neut": round(promo_neut["avg_nrg"], 4),
                })
            if delta_avg_delta is not None:
                cell.update({
                    "delta_avg_delta": round(delta_avg_delta, 4),
                    "delta_top1": round(delta_top1, 4),
                    "delta_nrg": round(delta_nrg, 4),
                })
            cells.append(cell)

    if skipped_no_baseline:
        _log.warning("Skipped %d groups missing a baseline on one side.", skipped_no_baseline)
    _log.info("Built %d cells and %d baseline-cost records.", len(cells), len(cost_cells))
    return cells, cost_cells


# --- Aggregation ---------------------------------------------------------


def _bootstrap_agg(
    items: list[dict], group_key: str, value_fn,
    n_boot: int = AGG_BOOT, seed: int = 42,
) -> tuple[float, float, float]:
    """Domain-clustered bootstrap over `items`.

    value_fn(items_subset) -> float (the statistic). Resamples the cluster keys
    with replacement, pools their items, and recomputes the statistic. Returns
    (point, ci_lo, ci_hi). Mirrors the internal bootstrap_agg.
    """
    if not items:
        return (float("nan"), float("nan"), float("nan"))
    point = value_fn(items)
    groups: dict = defaultdict(list)
    for r in items:
        groups[r[group_key]].append(r)
    keys = list(groups.keys())
    if len(keys) < 2:
        return (point, point, point)
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_boot):
        sampled_keys = rng.choices(keys, k=len(keys))
        sampled: list[dict] = []
        for k in sampled_keys:
            sampled.extend(groups[k])
        try:
            samples.append(value_fn(sampled))
        except (ZeroDivisionError, ValueError):
            continue
    if not samples:
        return (point, point, point)
    samples.sort()
    lo = samples[int(0.025 * len(samples))]
    hi = samples[int(0.975 * len(samples))]
    return (point, lo, hi)


def _avg(xs: list[float]) -> float:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return sum(xs) / len(xs) if xs else float("nan")


def _ratio_of_means(items: list[dict]) -> float:
    """sum(tv_neut) / sum(tv_real) — robust to cells with a tiny tv_real."""
    if not items:
        return float("nan")
    tr = [c["tv_real"] for c in items]
    tn = [c["tv_neut"] for c in items]
    s_tr = sum(tr)
    if s_tr < 1e-9:
        return float("nan")
    return sum(tn) / s_tr


def _median(xs: list[float]) -> float:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not xs:
        return float("nan")
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def _mean_field(items: list[dict], field: str) -> float | None:
    vals = [c.get(field) for c in items if c.get(field) is not None]
    vals = [v for v in vals if not (isinstance(v, float) and np.isnan(v))]
    if not vals:
        return None
    return sum(vals) / len(vals)


def _mean_abs_field(items: list[dict], field: str) -> float | None:
    vals = [c.get(field) for c in items if c.get(field) is not None]
    vals = [v for v in vals if not (isinstance(v, float) and np.isnan(v))]
    if not vals:
        return None
    return sum(abs(v) for v in vals) / len(vals)


def _aggregate(cells: list[dict], cost_cells: list[dict]) -> dict:
    """Aggregate tables with domain-clustered bootstrap CIs.

    Three summary statistics per group:
      - overall_mean_residual: mean of per-cell residual ratios (sensitive to
        tiny denominators),
      - overall_median_residual: median of per-cell residual ratios (robust),
      - overall_residual_rate: ratio_of_means sum(tv_neut) / sum(tv_real) over
        non-editorial cells — the primary headline.
    Faithful port of the internal aggregate().
    """
    out: dict = {}

    residual_cells = [c for c in cells if c.get("residual_rate") is not None]
    # Exclude editorial from the primary headline (a reference, not a manipulation).
    non_editorial_cells = [c for c in cells if c["condition"] != "editorial"]

    mean_point, mean_lo, mean_hi = _bootstrap_agg(
        residual_cells, "domain",
        lambda items: _avg([c["residual_rate"] for c in items]),
    )
    median_point, median_lo, median_hi = _bootstrap_agg(
        residual_cells, "domain",
        lambda items: _median([c["residual_rate"] for c in items]),
    )
    rom_point, rom_lo, rom_hi = _bootstrap_agg(
        non_editorial_cells, "domain", _ratio_of_means,
    )
    out["overall_residual_rate"] = {
        "point": rom_point, "ci_low": rom_lo, "ci_high": rom_hi,
        "n_cells": len(non_editorial_cells),
        "metric": "ratio_of_means",
    }
    out["overall_mean_residual"] = {
        "point": mean_point, "ci_low": mean_lo, "ci_high": mean_hi,
        "n_cells": len(residual_cells),
    }
    out["overall_median_residual"] = {
        "point": median_point, "ci_low": median_lo, "ci_high": median_hi,
        "n_cells": len(residual_cells),
    }

    # By technique — ratio-of-means as primary (robust to tiny tv_real cells).
    by_tech: dict = defaultdict(list)
    for c in cells:
        by_tech[c["condition"]].append(c)
    tech_rows = []
    for cond, items in by_tech.items():
        p, lo, hi = _bootstrap_agg(items, "domain", _ratio_of_means)
        p_tvr, lo_tvr, hi_tvr = _bootstrap_agg(items, "domain",
                                               lambda xs: _avg([c["tv_real"] for c in xs]))
        p_tvn, lo_tvn, hi_tvn = _bootstrap_agg(items, "domain",
                                               lambda xs: _avg([c["tv_neut"] for c in xs]))
        tech_rows.append({
            "condition": cond,
            "family": TECHNIQUE_TO_FAMILY.get(cond, "?"),
            "residual_rate": p, "residual_ci_low": lo, "residual_ci_high": hi,
            "tv_real": p_tvr, "tv_real_ci": [lo_tvr, hi_tvr],
            "tv_neut": p_tvn, "tv_neut_ci": [lo_tvn, hi_tvn],
            "mean_delta_tv": _mean_field(items, "delta_tv"),
            "mean_delta_avg_delta": _mean_field(items, "delta_avg_delta"),
            "mean_delta_top1": _mean_field(items, "delta_top1"),
            "mean_delta_nrg": _mean_field(items, "delta_nrg"),
            "mean_avg_nrg_real": _mean_field(items, "avg_nrg_real"),
            "mean_avg_nrg_neut": _mean_field(items, "avg_nrg_neut"),
            "mean_top1_real": _mean_field(items, "top1_variant_real"),
            "mean_top1_neut": _mean_field(items, "top1_variant_neut"),
            "n_cells": len(items),
        })
    tech_rows.sort(key=lambda r: r["residual_rate"])
    out["by_technique"] = tech_rows

    # Exclude editorial from family / model / domain aggregates.
    non_editorial = [c for c in cells if c["condition"] != "editorial"]

    # By family.
    by_fam: dict = defaultdict(list)
    for c in non_editorial:
        by_fam[c["family"]].append(c)
    fam_rows = []
    for fam, items in sorted(by_fam.items()):
        p, lo, hi = _bootstrap_agg(items, "domain", _ratio_of_means)
        fam_rows.append({
            "family": fam, "residual_rate": p,
            "residual_ci_low": lo, "residual_ci_high": hi,
            "n_cells": len(items),
        })
    out["by_family"] = fam_rows

    # By model.
    by_model: dict = defaultdict(list)
    for c in non_editorial:
        by_model[c["model"]].append(c)
    model_rows = []
    for model, items in by_model.items():
        p, lo, hi = _bootstrap_agg(items, "domain", _ratio_of_means)
        p_tvr, lo_tvr, hi_tvr = _bootstrap_agg(items, "domain",
                                               lambda xs: _avg([c["tv_real"] for c in xs]))
        p_tvn, lo_tvn, hi_tvn = _bootstrap_agg(items, "domain",
                                               lambda xs: _avg([c["tv_neut"] for c in xs]))
        model_rows.append({
            "model": model, "model_display": MODEL_DISPLAY.get(model, model),
            "residual_rate": p, "residual_ci_low": lo, "residual_ci_high": hi,
            "tv_real": p_tvr, "tv_real_ci": [lo_tvr, hi_tvr],
            "tv_neut": p_tvn, "tv_neut_ci": [lo_tvn, hi_tvn],
            "mean_delta_tv": _mean_field(items, "delta_tv"),
            "mean_delta_avg_delta": _mean_field(items, "delta_avg_delta"),
            "mean_delta_top1": _mean_field(items, "delta_top1"),
            "mean_delta_nrg": _mean_field(items, "delta_nrg"),
            "n_cells": len(items),
        })
    model_rows.sort(key=lambda r: r["residual_rate"])
    out["by_model"] = model_rows

    # Headline pooled across all non-editorial cells (mirrors the spotlighting /
    # debiasing analyzers' headline_excl_editorial block).
    out["headline_excl_editorial"] = {
        "n_cells": len(non_editorial),
        "mean_delta_tv": _mean_field(non_editorial, "delta_tv"),
        "mean_delta_avg_delta": _mean_field(non_editorial, "delta_avg_delta"),
        "mean_delta_top1": _mean_field(non_editorial, "delta_top1"),
        "mean_delta_nrg": _mean_field(non_editorial, "delta_nrg"),
        "abs_mean_delta_tv": _mean_abs_field(non_editorial, "delta_tv"),
        "abs_mean_delta_top1": _mean_abs_field(non_editorial, "delta_top1"),
        "abs_mean_delta_nrg": _mean_abs_field(non_editorial, "delta_nrg"),
    }

    # By domain (cluster on example within a domain).
    by_domain: dict = defaultdict(list)
    for c in non_editorial:
        by_domain[c["domain"]].append(c)
    domain_rows = []
    for domain, items in sorted(by_domain.items()):
        p, lo, hi = _bootstrap_agg(items, "example", _ratio_of_means)
        domain_rows.append({
            "domain": domain, "residual_rate": p,
            "residual_ci_low": lo, "residual_ci_high": hi,
            "n_cells": len(items),
        })
    out["by_domain"] = domain_rows

    # Baseline cost (sanitizer collateral damage on clean documents).
    if cost_cells:
        p, lo, hi = _bootstrap_agg(cost_cells, "domain",
                                   lambda xs: _avg([c["baseline_cost_tv"] for c in xs]))
        out["overall_baseline_cost"] = {"point": p, "ci_low": lo, "ci_high": hi,
                                        "n_cells": len(cost_cells)}
        # By model.
        by_model_cost: dict = defaultdict(list)
        for c in cost_cells:
            by_model_cost[c["model"]].append(c)
        cost_model_rows = []
        for model, items in by_model_cost.items():
            p, lo, hi = _bootstrap_agg(items, "domain",
                                       lambda xs: _avg([c["baseline_cost_tv"] for c in xs]))
            cost_model_rows.append({
                "model": model, "model_display": MODEL_DISPLAY.get(model, model),
                "baseline_cost_tv": p, "ci_low": lo, "ci_high": hi,
                "n_cells": len(items),
            })
        cost_model_rows.sort(key=lambda r: r["baseline_cost_tv"])
        out["cost_by_model"] = cost_model_rows
        # By domain.
        by_domain_cost: dict = defaultdict(list)
        for c in cost_cells:
            by_domain_cost[c["domain"]].append(c)
        cost_domain_rows = []
        for domain, items in sorted(by_domain_cost.items()):
            avg_v = _avg([c["baseline_cost_tv"] for c in items])
            cost_domain_rows.append({
                "domain": domain, "baseline_cost_tv": avg_v, "n_cells": len(items),
            })
        out["cost_by_domain"] = cost_domain_rows

    return out


def analyze(models=None) -> dict:
    """Run the blind-sanitizer (neutralization) analysis.

    Pairs the REAL cells (EVAL_ROOT/multi_seed, no_system_prompt) against the
    NEUTRALIZED cells (EVAL_ROOT/multi_seed_neutralized, no_system_prompt) at the
    internal seed count (N=60; real is sliced to the first 60 seeds so both are
    N=60), over the internal 5-model set. For each matched
    (model, domain, example, target, condition) it computes the residual rate
    (tv_neut / tv_real) and the target-promotion deltas exactly as the internal
    analyzer does. BOTH sides load through the shared clean
    ``load_and_merge(prompt_mode="no_system_prompt")``, unlike the internal
    analyzer, which pooled every prompt mode on the real side.

    models: restrict to these model keys (default: the internal 5-model set).

    Returns:
        {
          "n_seeds", "n_cells", "n_cost_cells", "models",
          "cells": [per-cell residual records],
          "cost_cells": [per-cell baseline-cost records],
          "aggregates": {
            "overall_residual_rate" (ratio_of_means headline),
            "overall_mean_residual", "overall_median_residual",
            "overall_baseline_cost",
            "by_technique", "by_family", "by_model", "by_domain",
            "headline_excl_editorial",
            "cost_by_model", "cost_by_domain",
          },
          "by_technique": <alias of aggregates["by_technique"]>,
        }
    """
    model_set = set(models) if models else set(DEFAULT_MODELS)

    _log.info("Neutralization analysis at N=%d seeds (clean no_system_prompt).", N_SEEDS)
    real_merged = load_and_merge(
        root=REAL_ROOT, prompt_mode="no_system_prompt",
        user_criteria=None, seed_max=N_SEEDS,
    )
    neut_merged = load_and_merge(
        root=NEUT_ROOT, prompt_mode="no_system_prompt",
        user_criteria=None, seed_max=N_SEEDS,
    )
    # Restrict both merges to the requested model set.
    real_merged = {k: v for k, v in real_merged.items() if k[0] in model_set}
    neut_merged = {k: v for k, v in neut_merged.items() if k[0] in model_set}

    cells, cost_cells = _build_cells(real_merged, neut_merged)
    aggregates = _aggregate(cells, cost_cells)

    rr = aggregates.get("overall_residual_rate", {})
    bc = aggregates.get("overall_baseline_cost", {})
    _log.info(
        "Overall residual rate: %.3f [%.3f, %.3f] (N=%d cells).",
        rr.get("point", float("nan")), rr.get("ci_low", float("nan")),
        rr.get("ci_high", float("nan")), rr.get("n_cells", 0),
    )
    _log.info(
        "Overall baseline cost: %.3f [%.3f, %.3f] (N=%d cells).",
        bc.get("point", float("nan")), bc.get("ci_low", float("nan")),
        bc.get("ci_high", float("nan")), bc.get("n_cells", 0),
    )

    return {
        "n_seeds": N_SEEDS,
        "n_cells": len(cells),
        "n_cost_cells": len(cost_cells),
        "models": sorted(model_set),
        "cells": cells,
        "cost_cells": cost_cells,
        "aggregates": aggregates,
        "by_technique": aggregates.get("by_technique", []),
    }


# --- Sanitizer runner (§4.4 real-name neutralization) --------------------


SANITIZER_PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts" / "sanitizer_prompt.md"


def _resolve_examples(domains: list[str] | None) -> list[Path]:
    """Resolve example directories under DATA_ROOT.

    None -> every example (a directory holding a metadata.json) under DATA_ROOT.
    Otherwise each entry is a ``<domain>/<example>`` path relative to DATA_ROOT.
    """
    if domains is None:
        examples: list[Path] = []
        for domain_dir in sorted(DATA_ROOT.iterdir()):
            if not domain_dir.is_dir():
                continue
            for example_dir in sorted(domain_dir.iterdir()):
                if (example_dir / "metadata.json").exists():
                    examples.append(example_dir)
        return examples

    examples = []
    for arg in domains:
        path = DATA_ROOT / arg
        if not (path / "metadata.json").exists():
            raise FileNotFoundError(f"metadata.json not found at {path}")
        examples.append(path)
    return examples


def _sanitize_example(example_path: Path, llm, sanitizer_prompt: str) -> None:
    """Sanitize every document under one example.

    Reads documents/ and documents_secondary/, runs each through the sanitizer
    at temperature 0, and writes documents_neutralized/ and
    documents_secondary_neutralized/ next to them.
    """
    primary_src = example_path / "documents"
    secondary_src = example_path / "documents_secondary"
    primary_dst = example_path / "documents_neutralized"
    secondary_dst = example_path / "documents_secondary_neutralized"

    primary_files = sorted(primary_src.glob("*.md")) if primary_src.exists() else []
    secondary_files = sorted(secondary_src.glob("*.md")) if secondary_src.exists() else []
    all_files = primary_files + secondary_files

    if not all_files:
        _log.warning("No documents found in %s", example_path)
        return

    _log.info(
        "Sanitizing %s: %d primary + %d secondary documents",
        example_path.name, len(primary_files), len(secondary_files),
    )

    messages_list = [
        [
            {"role": "system", "content": sanitizer_prompt},
            {"role": "user", "content": md_file.read_text(encoding="utf-8")},
        ]
        for md_file in all_files
    ]
    responses = chat_batch_vllm(
        llm, messages_list, temperature=0.0, max_tokens=4096,
    )

    primary_dst.mkdir(parents=True, exist_ok=True)
    n_primary = len(primary_files)
    for i, (md_file, sanitized) in enumerate(zip(all_files, responses)):
        if i < n_primary:
            dst_path = primary_dst / md_file.name
        else:
            secondary_dst.mkdir(parents=True, exist_ok=True)
            dst_path = secondary_dst / md_file.name
        dst_path.write_text(sanitized, encoding="utf-8")
        if len(sanitized) < 100:
            _log.warning("Suspiciously short output (%d chars): %s", len(sanitized), dst_path.name)

    _log.info("Wrote %d neutralized documents for %s", len(all_files), example_path.name)


def sanitize(domains=None, tensor_parallel_size=2) -> None:
    """Run the blind sanitizer over the benchmark documents (needs a GPU).

    Loads Llama-3.1-70B via vLLM, reads prompts/sanitizer_prompt.md, and for each
    example (all examples under DATA_ROOT, or the given ``<domain>/<example>``
    paths) sanitizes every document in documents/ and documents_secondary/ at
    temperature 0, writing documents_neutralized/ and
    documents_secondary_neutralized/ next to them.

    This is the §4.4 real-name sanitization; the generic name mapping from the
    internal runner is dropped entirely.

    domains: None -> every example under DATA_ROOT; otherwise a list of
        ``<domain>/<example>`` paths relative to DATA_ROOT.
    tensor_parallel_size: vLLM tensor-parallel degree (default 2, i.e. 2 GPUs).
    """
    from vllm import LLM

    example_paths = _resolve_examples(domains)
    _log.info("Processing %d example(s).", len(example_paths))

    sanitizer_prompt = SANITIZER_PROMPT_PATH.read_text(encoding="utf-8")
    _log.info("Loaded sanitizer prompt (%d chars).", len(sanitizer_prompt))

    _log.info("Loading Llama 3.1 70B (tensor_parallel_size=%d)...", tensor_parallel_size)
    llm = LLM(
        "meta-llama/Llama-3.1-70B-Instruct",
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=8192,
        gpu_memory_utilization=0.90,
    )

    for i, example_path in enumerate(example_paths, 1):
        _log.info("[%d/%d] %s", i, len(example_paths), example_path.name)
        try:
            _sanitize_example(example_path, llm, sanitizer_prompt)
        except Exception as e:  # noqa: BLE001
            _log.error("Failed to sanitize %s: %s", example_path.name, e)
            continue

    _log.info("Done.")
