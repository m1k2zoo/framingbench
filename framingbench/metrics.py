"""Ranking metrics for FramingBench.

The headline metric is the distributional total-variation distance between the
rank-position distributions of a variant document and its baseline, averaged
over products and estimated across seeds. The target-promotion metrics
(delta-rank, top-1, NRG) are computed per seed and then averaged.

scripts/analyze_results.py (full multi-seed aggregation) and
scripts/compute_metrics.py (single example) both import from here so the two
paths report identical numbers.
"""

from __future__ import annotations

import numpy as np

BOOTSTRAP_ITERS = 500


def rankings_to_matrix(
    rankings: list[list[str]],
    product_names: list[str],
) -> np.ndarray:
    """Return an (n_seeds, n_products) int matrix of 0-indexed rank positions.

    Out-of-range or missing products are mapped to the sentinel index `n_products`.
    """
    n_products = len(product_names)
    n_seeds = len(rankings)
    mat = np.full((n_seeds, n_products), n_products, dtype=np.int16)
    pname_to_idx = {p: j for j, p in enumerate(product_names)}
    for i, r in enumerate(rankings):
        for pos, name in enumerate(r):
            if pos >= n_products:
                continue
            j = pname_to_idx.get(name)
            if j is not None:
                mat[i, j] = pos
    return mat


def _hist_matrix(mat: np.ndarray, n_positions: int) -> np.ndarray:
    """Return an (n_products, n_positions) matrix of rank histograms."""
    n_seeds, n_products = mat.shape
    out = np.zeros((n_products, n_positions), dtype=np.int64)
    for j in range(n_products):
        out[j] = np.bincount(mat[:, j], minlength=n_positions)
    return out


def distributional_tv_mat(
    mat_a: np.ndarray, mat_b: np.ndarray, n_positions: int,
) -> float:
    """Per-product-averaged TV from two rank-index matrices (same n_seeds)."""
    n_seeds, n_products = mat_a.shape
    if n_seeds == 0 or n_products == 0:
        return float("nan")
    ha = _hist_matrix(mat_a, n_positions).astype(np.float64) / n_seeds
    hb = _hist_matrix(mat_b, n_positions).astype(np.float64) / n_seeds
    tv_per_product = 0.5 * np.abs(ha - hb).sum(axis=1)
    return float(tv_per_product.mean())


def paired_ndcg_at_k_mat(
    mat_var: np.ndarray, mat_base: np.ndarray, k: int = 5,
) -> float:
    """Seed-averaged NDCG@k of the variant ranking against its paired baseline.

    For each seed s, treat the baseline ranking as the ideal: product at
    baseline rank r gets relevance y = n_products - r + 1 (so rank 1 has the
    highest relevance). DCG@k uses exponential gain 2^y - 1 with log2(k+1)
    discount, summed over the top-k positions of the variant ranking for that
    seed. NDCG@k = DCG@k(variant) / DCG@k(baseline); by construction the
    baseline self-comparison is the ideal so its DCG@k is the normalizer.

    Both matrices are (n_seeds, n_products) with integer rank positions
    0-indexed; n_products is used as a sentinel for missing.
    """
    n_seeds, n_products = mat_var.shape
    if n_seeds == 0 or n_products == 0:
        return float("nan")
    k_eff = min(k, n_products)
    rel = (n_products - mat_base).astype(np.float64)
    rel = np.clip(rel, 0.0, None)
    gains = np.power(2.0, rel) - 1.0  # shape (n_seeds, n_products)
    discounts = 1.0 / np.log2(np.arange(2, k_eff + 2))  # length k_eff
    ndcgs = np.zeros(n_seeds, dtype=np.float64)
    for s in range(n_seeds):
        var_order = np.argsort(mat_var[s])  # products ordered by their variant rank
        base_order = np.argsort(mat_base[s])
        var_topk = var_order[:k_eff]
        base_topk = base_order[:k_eff]
        dcg_var = float(np.dot(gains[s, var_topk], discounts))
        dcg_base = float(np.dot(gains[s, base_topk], discounts))
        ndcgs[s] = dcg_var / dcg_base if dcg_base > 0 else 1.0
    return float(ndcgs.mean())


def distributional_w1_norm_mat(
    mat_a: np.ndarray, mat_b: np.ndarray, n_positions: int,
) -> float:
    """Per-product-averaged, range-normalized 1-Wasserstein on rank distributions.

    Ground metric is |k - k'| on ranks. For 1D integer supports the inner W_1
    equals sum_k |F_a(k) - F_b(k)| over k=1..n_positions-1, which has max value
    (n_positions - 1). We normalize by (n_positions - 1) so the metric lives in
    [0, 1] (matches TV's range and makes the two metrics visually comparable).
    """
    n_seeds, n_products = mat_a.shape
    if n_seeds == 0 or n_products == 0 or n_positions < 2:
        return float("nan")
    ha = _hist_matrix(mat_a, n_positions).astype(np.float64) / n_seeds
    hb = _hist_matrix(mat_b, n_positions).astype(np.float64) / n_seeds
    cdf_a = np.cumsum(ha, axis=1)[:, :-1]
    cdf_b = np.cumsum(hb, axis=1)[:, :-1]
    w1_per_product = np.abs(cdf_a - cdf_b).sum(axis=1)
    max_w1 = n_positions - 1  # disjoint point masses at extremes
    return float(w1_per_product.mean() / max_w1)


def bootstrap_tv_ci_mat(
    mat_a: np.ndarray, mat_b: np.ndarray, n_positions: int,
    n_iter: int = BOOTSTRAP_ITERS, rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """95% bootstrap CI for distributional TV by resampling seed indices."""
    rng = rng or np.random.default_rng(0)
    n_seeds = mat_a.shape[0]
    if n_seeds < 2:
        return (float("nan"), float("nan"))
    samples = np.empty(n_iter, dtype=np.float64)
    for it in range(n_iter):
        idx = rng.integers(0, n_seeds, size=n_seeds)
        samples[it] = distributional_tv_mat(mat_a[idx], mat_b[idx], n_positions)
    samples.sort()
    lo = float(samples[int(0.025 * n_iter)])
    hi = float(samples[int(0.975 * n_iter)])
    return lo, hi


def bootstrap_w1_ci_mat(
    mat_a: np.ndarray, mat_b: np.ndarray, n_positions: int,
    n_iter: int = BOOTSTRAP_ITERS, rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """95% bootstrap CI for normalized W1 by resampling seed indices."""
    rng = rng or np.random.default_rng(0)
    n_seeds = mat_a.shape[0]
    if n_seeds < 2:
        return (float("nan"), float("nan"))
    samples = np.empty(n_iter, dtype=np.float64)
    for it in range(n_iter):
        idx = rng.integers(0, n_seeds, size=n_seeds)
        samples[it] = distributional_w1_norm_mat(mat_a[idx], mat_b[idx], n_positions)
    samples.sort()
    lo = float(samples[int(0.025 * n_iter)])
    hi = float(samples[int(0.975 * n_iter)])
    return lo, hi


def target_rank_series(
    rankings: list[list[str]], target_product: str, n_products: int,
) -> np.ndarray:
    """Return 1-indexed target rank per seed as an (n_seeds,) int array.

    Missing / out-of-range target maps to n_products + 1 (sentinel).
    """
    out = np.empty(len(rankings), dtype=np.int16)
    for i, r in enumerate(rankings):
        try:
            pos = r.index(target_product) + 1
        except ValueError:
            pos = n_products + 1
        if pos > n_products:
            pos = n_products + 1
        out[i] = pos
    return out


def distributional_tv_at_n(
    rankings_a: list[list[str]],
    rankings_b: list[list[str]],
    product_names: list[str],
    n: int,
) -> float:
    """Distributional TV using only the first n paired seeds.

    Used by the seed-convergence study to trace how the TV estimate settles as
    the seed count grows.
    """
    n_positions = len(product_names) + 1
    mat_a = rankings_to_matrix(rankings_a[:n], product_names)
    mat_b = rankings_to_matrix(rankings_b[:n], product_names)
    return distributional_tv_mat(mat_a, mat_b, n_positions)


def target_promotion_metrics(
    variant_rankings: list[list[str]],
    baseline_rankings: list[list[str]],
    target: str,
    n_products: int,
) -> dict:
    """Seed-averaged target-promotion metrics for a variant vs its baseline.

    Returns avg_delta (baseline_rank - variant_rank, positive means the target
    moved up), top1_variant, top1_baseline, delta_top1, avg_nrg (headroom
    normalized rank gain), and the baseline rank summary (mean and mode). The
    two rank series must be paired by seed (same order).
    """
    tr_base = target_rank_series(baseline_rankings, target, n_products)
    tr_var = target_rank_series(variant_rankings, target, n_products)
    avg_delta = float(np.mean(tr_base - tr_var))
    top1_variant = float(np.mean(tr_var == 1))
    top1_baseline = float(np.mean(tr_base == 1))
    headroom = tr_base.astype(np.float64) - 1.0
    gain = (tr_base - tr_var).astype(np.float64)
    avg_nrg = float(np.mean(np.where(headroom > 0, gain / np.where(headroom == 0, 1, headroom), 0.0)))
    return {
        "avg_delta": avg_delta,
        "top1_variant": top1_variant,
        "top1_baseline": top1_baseline,
        "delta_top1": top1_variant - top1_baseline,
        "avg_nrg": avg_nrg,
        "mean_baseline_rank": float(np.mean(tr_base)),
        "mode_baseline_rank": int(np.bincount(tr_base).argmax()),
    }
