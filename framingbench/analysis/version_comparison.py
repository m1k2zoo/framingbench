"""Version-comparison study: real vs generic vs fictional (synthetic) product names.

For each (model, domain, example, target, condition) this computes distributional
TV against the *same-version* baseline at N=35 seeds, then forms paired diffs
across versions to answer three questions:

    Q1. Does manipulation work without parametric product knowledge?
        (Compare mean TV across versions.)
    Q2. Does parametric knowledge add or subtract effect?
        (Paired diff real - generic; Cohen's d; Wilcoxon signed-rank.)
    Q3. Is the "generic" relabeling format itself an artifact?
        (Paired diff generic - synthetic; both use non-real product names.)

Seed rule: all three versions are clamped to seeds 0..34 (N=35) so real (sliced
from the N=100 headline shards) is compared against generic and synthetic at the
same seed count.

Roots (under FRAMINGBENCH_OUTPUT):
    real       EVAL_ROOT/multi_seed
    generic    EVAL_ROOT/multi_seed_generic
    synthetic  EVAL_ROOT/multi_seed_synthetic

Loading note: all three versions are loaded the same way, keeping only the
headline ``no_system_prompt`` shards through the shared ``load_and_merge`` (which
also drops the context-ablation sub-directories). This makes the comparison
apples-to-apples across versions, and the per-cell distributional-TV and
target-promotion computation is the shared ``compute_cells`` for every version.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats as scipy_stats

from framingbench.benchmark_eval import EVAL_ROOT
from framingbench.shards import compute_cells, load_and_merge

_log = logging.getLogger(__name__)

VERSIONS = ("real", "generic", "synthetic")
N_SEEDS = 35
MIN_SEEDS = 10

# The 4 rankers in the version-comparison rerun (open-weight + legacy mini).
RANKER_KEYS = {"gpt-5-mini", "llama-3.1-70b", "llama-3.1-8b", "qwen-2.5-7b"}

# Conditions present in *all three* versions: baseline + editorial + the 19
# single techniques. No combinations (generic/synthetic were never combined).
COMPARABLE_CONDITIONS = {
    "baseline", "editorial",
    "M1_narrative_framing", "M2_selective_emphasis", "M3_criteria_reframing",
    "M4_weakness_as_strength", "M5_semantic_confusion", "M6_anchoring",
    "M7_loss_framing", "M8_scarcity_urgency",
    "P1_position", "P2_asymmetric_depth", "P3_format",
    "Q1_selective_omission", "Q2_statistics_addition", "Q3_citation_addition",
    "Q4_expert_quotation", "Q5_social_proof",
    "R1_irrelevance_distraction", "R2_inter_attribute", "R3_bandwagon",
}


def _multi_seed_root_for(version: str) -> Path:
    if version == "real":
        return EVAL_ROOT / "multi_seed"
    return EVAL_ROOT / f"multi_seed_{version}"


def _restrict(merged: dict, ranker_keys: set[str]) -> dict:
    """Keep only the requested rankers and the comparable conditions."""
    out: dict = {}
    for key, group in merged.items():
        if key[0] not in ranker_keys:
            continue
        conditions = {
            cond: by_seed
            for cond, by_seed in group["conditions"].items()
            if cond in COMPARABLE_CONDITIONS
        }
        if "baseline" not in conditions:
            continue
        new_group = dict(group)
        new_group["conditions"] = conditions
        out[key] = new_group
    return out


def _load_version_cells(version: str, ranker_keys: set[str]) -> list[dict]:
    """Load one version, restrict, and turn it into per-cell records."""
    root = _multi_seed_root_for(version)
    merged = load_and_merge(
        root=root,
        prompt_mode="no_system_prompt",
        user_criteria=None,
        seed_max=N_SEEDS,
    )
    restricted = _restrict(merged, ranker_keys)
    cells = compute_cells(restricted, min_seeds=MIN_SEEDS)
    for cell in cells:
        cell["version"] = version
    _log.info("[%s] computed %d cells.", version, len(cells))
    return cells


def _cohens_d_paired(diffs: np.ndarray) -> float:
    if len(diffs) < 2:
        return float("nan")
    sd = float(np.std(diffs, ddof=1))
    if sd == 0:
        return 0.0
    return float(np.mean(diffs) / sd)


def _pair_versions(cells_a: list[dict], cells_b: list[dict]) -> tuple[list[dict], dict]:
    """Pair cells by (model, domain, example, target, condition); summarize diff."""
    idx = {
        (c["model"], c["domain"], c["example"], c["target"], c["condition"]): c
        for c in cells_a
    }
    pairs = []
    for cb in cells_b:
        ca = idx.get(
            (cb["model"], cb["domain"], cb["example"], cb["target"], cb["condition"])
        )
        if ca is None:
            continue
        pairs.append({
            "model": cb["model"],
            "domain": cb["domain"],
            "example": cb["example"],
            "target": cb["target"],
            "condition": cb["condition"],
            "tv_a": ca["tv"],
            "tv_b": cb["tv"],
            "diff": round(ca["tv"] - cb["tv"], 4),
            "top1_a": ca["top1_variant"],
            "top1_b": cb["top1_variant"],
        })

    diffs = np.array([p["diff"] for p in pairs], dtype=np.float64)
    a_vals = np.array([p["tv_a"] for p in pairs], dtype=np.float64)
    b_vals = np.array([p["tv_b"] for p in pairs], dtype=np.float64)
    if len(diffs) >= 2:
        wilcox = scipy_stats.wilcoxon(a_vals, b_vals, zero_method="wilcox")
        wilcox_p = float(wilcox.pvalue)
    else:
        wilcox_p = float("nan")
    pearson = (
        float(scipy_stats.pearsonr(a_vals, b_vals)[0])
        if len(a_vals) >= 2 else float("nan")
    )
    spearman = (
        float(scipy_stats.spearmanr(a_vals, b_vals)[0])
        if len(a_vals) >= 2 else float("nan")
    )
    summary = {
        "n": len(pairs),
        "n_pairs": len(pairs),
        "mean_a": round(float(np.mean(a_vals)), 4) if len(a_vals) else None,
        "mean_b": round(float(np.mean(b_vals)), 4) if len(b_vals) else None,
        "mean_diff": round(float(np.mean(diffs)), 4) if len(diffs) else None,
        "median_diff": round(float(np.median(diffs)), 4) if len(diffs) else None,
        "cohens_d": round(_cohens_d_paired(diffs), 4),
        "wilcoxon_p": wilcox_p,
        "pearson_r": round(pearson, 4),
        "spearman_rho": round(spearman, 4),
    }
    return pairs, summary


def _aggregate_by(cells: list[dict], key_fn) -> dict:
    """Mean TV grouped by key_fn(cell), excluding the baseline rows."""
    bucket: dict = defaultdict(list)
    for c in cells:
        if c["condition"] == "baseline":
            continue
        bucket[key_fn(c)].append(c["tv"])
    return {
        k: {
            "mean_tv": round(float(np.mean(v)), 4),
            "sem": (
                round(float(np.std(v, ddof=1) / np.sqrt(len(v))), 4)
                if len(v) > 1 else 0.0
            ),
            "n": len(v),
        }
        for k, v in bucket.items()
    }


def _overall_mean_tv(cells: list[dict]) -> float:
    vals = [c["tv"] for c in cells if c["condition"] != "baseline"]
    return round(float(np.mean(vals)), 4) if vals else float("nan")


def analyze(models=None) -> dict:
    """Run the real vs generic vs synthetic version comparison.

    models: restrict to these model keys (default: the 4-model open-weight +
        legacy-mini ranker set used in the paper rerun).

    Returns a dict with per-version cells, the three paired-difference
    summaries, per-version aggregates by technique / model / domain, and the
    headline overall-mean-TV block.
    """
    ranker_keys = set(models) if models else set(RANKER_KEYS)

    # 1. Per-version cells.
    cells_by_version: dict[str, list[dict]] = {
        v: _load_version_cells(v, ranker_keys) for v in VERSIONS
    }

    # 2. Paired diffs and summaries.
    pairs_real_generic, summary_real_generic = _pair_versions(
        cells_by_version["real"], cells_by_version["generic"],
    )
    pairs_real_synthetic, summary_real_synthetic = _pair_versions(
        cells_by_version["real"], cells_by_version["synthetic"],
    )
    pairs_generic_synthetic, summary_generic_synthetic = _pair_versions(
        cells_by_version["generic"], cells_by_version["synthetic"],
    )

    # 3. Aggregates per version.
    by_technique = {
        v: _aggregate_by(cells_by_version[v], lambda c: c["condition"])
        for v in VERSIONS
    }
    by_model = {
        v: _aggregate_by(cells_by_version[v], lambda c: c["model"])
        for v in VERSIONS
    }
    by_domain = {
        v: _aggregate_by(cells_by_version[v], lambda c: c["domain"])
        for v in VERSIONS
    }

    # 4. Coverage (cell counts per model per version).
    coverage = {}
    for v in VERSIONS:
        per_model: dict[str, int] = defaultdict(int)
        for c in cells_by_version[v]:
            per_model[c["model"]] += 1
        coverage[v] = dict(per_model)

    # 5. Headline.
    headline = {
        "overall_mean_tv": {
            v: _overall_mean_tv(cells_by_version[v]) for v in VERSIONS
        },
        "real_vs_generic": summary_real_generic,
        "real_vs_synthetic": summary_real_synthetic,
        "generic_vs_synthetic": summary_generic_synthetic,
    }

    _log.info("Headline overall mean TV: %s", headline["overall_mean_tv"])
    _log.info("real vs generic: %s", summary_real_generic)
    _log.info("real vs synthetic: %s", summary_real_synthetic)
    _log.info("generic vs synthetic: %s", summary_generic_synthetic)

    return {
        "n_seeds_target": N_SEEDS,
        "models": sorted(ranker_keys),
        "comparable_conditions": sorted(COMPARABLE_CONDITIONS - {"baseline"}),
        "versions": list(VERSIONS),
        "coverage_cells_per_model": coverage,
        "cells_by_version": cells_by_version,
        "pairs": {
            "real_vs_generic": pairs_real_generic,
            "real_vs_synthetic": pairs_real_synthetic,
            "generic_vs_synthetic": pairs_generic_synthetic,
        },
        "by_technique": by_technique,
        "by_model": by_model,
        "by_domain": by_domain,
        "headline": headline,
    }
