"""Seed-convergence analysis for the multi-seed evaluation.

Faithful port of the internal seed-convergence study. For each
(model, domain, example, target, condition) it traces a running TV(n) curve
against that group's baseline, using the first n seeds common to the variant
and the baseline (n = 1 .. N). The summary reports how quickly the aggregate
median TV settles:

  - knee_n_tol_002: the smallest n at which the aggregate median TV is within
    0.02 of the final median AND stays within 0.02 for every larger n.
  - median_abs_delta_50_to_N: median over curves of |TV(50) - TV(N)|.

The release loads and merges shards through framingbench.shards.load_and_merge
and computes the running TV with framingbench.metrics.distributional_tv_at_n,
which reproduce the internal merge (legacy technique renames, llama_extracted
filter) and TV definition exactly.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from statistics import median

from framingbench.metrics import distributional_tv_at_n
from framingbench.shards import load_and_merge

_log = logging.getLogger(__name__)

# The convergence figure in the paper was computed over the original Step-1b
# arms (before the flagship / extra arms were appended to the shard tree). The
# aggregate median TV — and therefore the knee and the 50->N stability metric —
# is defined on that model set, so when the caller does not restrict the models
# we default to it to reproduce the paper numbers. Passing an explicit `models`
# list overrides this (for example to include the flagship arms).
PAPER_MODELS = ("gpt-5-mini", "llama-3.1-70b", "llama-3.1-8b", "qwen-2.5-7b")


def curves_for_group(
    group_key: tuple[str, str, str, str],
    group: dict,
    n_max: int,
) -> list[dict]:
    """Compute the TV(n) curve for each non-baseline condition in the group."""
    model_key, domain, example, target = group_key
    conditions = group["conditions"]
    product_names = group["product_names"]

    if "baseline" not in conditions:
        _log.warning("No baseline for %s; skipping group.", group_key)
        return []

    baseline_rankings_by_seed = conditions["baseline"]

    curves = []
    for cond, rankings_by_seed in conditions.items():
        if cond == "baseline":
            continue
        # Build ordered-by-seed lists using seeds common to both
        common_seeds = sorted(
            set(rankings_by_seed.keys()) & set(baseline_rankings_by_seed.keys())
        )
        if len(common_seeds) < 2:
            continue
        ordered_a = [rankings_by_seed[s] for s in common_seeds]
        ordered_b = [baseline_rankings_by_seed[s] for s in common_seeds]
        n_available = min(len(common_seeds), n_max)

        tv_by_n = []
        for n in range(1, n_available + 1):
            tv_by_n.append(
                round(
                    distributional_tv_at_n(
                        ordered_a, ordered_b, product_names, n,
                    ),
                    4,
                )
            )
        curves.append({
            "model_key": model_key,
            "domain": domain,
            "example": example,
            "target": target,
            "condition": cond,
            "n_seeds": n_available,
            "tv_by_n": tv_by_n,
        })
    return curves


def summarize_convergence(curves: list[dict]) -> dict:
    """Aggregate-median TV per n, plus the knee and 50->N stability metrics."""
    if not curves:
        return {"n_max": 0, "per_n": [], "per_model": {}}
    n_max = max(c["n_seeds"] for c in curves)

    per_n_values: dict[int, list[float]] = defaultdict(list)
    per_model_per_n: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))

    for c in curves:
        for n, tv in enumerate(c["tv_by_n"], start=1):
            per_n_values[n].append(tv)
            per_model_per_n[c["model_key"]][n].append(tv)

    summary_per_n = []
    for n in range(1, n_max + 1):
        vals = sorted(per_n_values.get(n, []))
        if not vals:
            continue
        q1 = vals[len(vals) // 4] if len(vals) >= 4 else vals[0]
        q3 = vals[(3 * len(vals)) // 4] if len(vals) >= 4 else vals[-1]
        summary_per_n.append({
            "n": n,
            "median": round(median(vals), 4),
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "count": len(vals),
        })

    per_model_summary = {}
    for model_key, per_n in per_model_per_n.items():
        rows = []
        for n in range(1, n_max + 1):
            vals = per_n.get(n, [])
            if not vals:
                continue
            rows.append({"n": n, "median": round(median(vals), 4), "count": len(vals)})
        per_model_summary[model_key] = rows

    # Knee estimate: smallest n where |median(n) - median(N)| < 0.02 and stays within for all larger n
    knee_n = None
    if summary_per_n:
        final = summary_per_n[-1]["median"]
        TOL = 0.02
        for i, row in enumerate(summary_per_n):
            if abs(row["median"] - final) <= TOL:
                # check all later too
                if all(abs(r["median"] - final) <= TOL for r in summary_per_n[i:]):
                    knee_n = row["n"]
                    break

    # Stability metric: TV estimate delta between n=50 and n=N per curve
    deltas_50_to_N = []
    for c in curves:
        if c["n_seeds"] >= 50:
            tv50 = c["tv_by_n"][49]
            tvN = c["tv_by_n"][-1]
            deltas_50_to_N.append(abs(tvN - tv50))
    delta_median = round(median(deltas_50_to_N), 4) if deltas_50_to_N else None

    return {
        "n_max": n_max,
        "per_n": summary_per_n,
        "per_model": per_model_summary,
        "knee_n_tol_002": knee_n,
        "median_abs_delta_50_to_N": delta_median,
        "n_curves": len(curves),
    }


def analyze(prompt_mode: str = "no_system_prompt", models: list[str] | None = None) -> dict:
    """Run the seed-convergence analysis over the merged multi-seed shards.

    prompt_mode: keep only shards under this prompt-mode path segment.
    models: restrict the merged groups to these model keys. Defaults to the
        paper's Step-1b model set (PAPER_MODELS); pass an explicit list to
        include other arms.

    Returns {"n_max", "curves", "summary"} with the internal knee/median
    definitions preserved exactly.
    """
    merged = load_and_merge(prompt_mode=prompt_mode)

    model_filter = set(models) if models is not None else set(PAPER_MODELS)

    # Drop groups with zero extracted seeds (pending extraction), and restrict
    # to the selected model set.
    ready = {
        k: g for k, g in merged.items()
        if g["n_seeds_observed"] > 0 and k[0] in model_filter
    }
    _log.info("Groups with extracted seeds: %d / %d", len(ready), len(merged))
    if not ready:
        _log.error("No groups have extracted rankings.")
        return {
            "n_max": 0,
            "curves": [],
            "summary": {"n_max": 0, "knee_n_tol_002": None,
                        "median_abs_delta_50_to_N": None, "n_curves": 0},
        }

    observed = [g["n_seeds_observed"] for g in ready.values()]
    n_max = max(observed)
    _log.info("n_seeds per ready group: min=%d max=%d (using N=%d)",
              min(observed), max(observed), n_max)

    all_curves: list[dict] = []
    for key, group in ready.items():
        all_curves.extend(curves_for_group(key, group, n_max))

    full_summary = summarize_convergence(all_curves)

    summary = {
        "n_max": full_summary.get("n_max", n_max),
        "knee_n_tol_002": full_summary.get("knee_n_tol_002"),
        "median_abs_delta_50_to_N": full_summary.get("median_abs_delta_50_to_N"),
        "n_curves": full_summary.get("n_curves", len(all_curves)),
    }

    _log.info("Convergence: %d curves, n_max=%d, knee=%s, median|Δ50→N|=%s",
              len(all_curves), n_max, summary["knee_n_tol_002"],
              summary["median_abs_delta_50_to_N"])

    return {
        "n_max": n_max,
        "curves": all_curves,
        "summary": summary,
    }
