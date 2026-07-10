"""Unit tests for the ranking metrics."""

from framingbench.metrics import (
    distributional_tv_at_n,
    distributional_tv_mat,
    rankings_to_matrix,
    target_promotion_metrics,
    target_rank_series,
)

NAMES = ["A", "B", "C"]
N_POSITIONS = len(NAMES) + 1


def test_rankings_to_matrix_positions():
    mat = rankings_to_matrix([["A", "B", "C"]], NAMES)
    assert mat.tolist() == [[0, 1, 2]]


def test_missing_product_maps_to_sentinel():
    # B is absent, so it gets the sentinel index (n_products = 3).
    mat = rankings_to_matrix([["A", "C"]], NAMES)
    assert mat.tolist() == [[0, 3, 1]]


def test_tv_identical_rankings_is_zero():
    mat = rankings_to_matrix([["A", "B", "C"], ["A", "B", "C"]], NAMES)
    assert distributional_tv_mat(mat, mat, N_POSITIONS) == 0.0


def test_tv_single_swap():
    # Swap the top two. A and B change position, C stays.
    # Per-product TV is 1 for A, 1 for B, 0 for C, so the mean is 2/3.
    var = rankings_to_matrix([["B", "A", "C"]], NAMES)
    base = rankings_to_matrix([["A", "B", "C"]], NAMES)
    assert abs(distributional_tv_mat(var, base, N_POSITIONS) - 2 / 3) < 1e-9


def test_tv_is_symmetric():
    var = rankings_to_matrix([["C", "B", "A"]], NAMES)
    base = rankings_to_matrix([["A", "B", "C"]], NAMES)
    ab = distributional_tv_mat(var, base, N_POSITIONS)
    ba = distributional_tv_mat(base, var, N_POSITIONS)
    assert abs(ab - ba) < 1e-12


def test_target_rank_series_one_indexed():
    series = target_rank_series([["A", "B", "C"], ["B", "A", "C"]], "B", 3)
    assert series.tolist() == [2, 1]


def test_target_rank_series_missing_is_sentinel():
    series = target_rank_series([["A", "C"]], "B", 3)
    assert series.tolist() == [4]  # n_products + 1


def test_distributional_tv_at_n_uses_first_n_seeds():
    # Seed 0 is a swap (per-product TV 2/3), seed 1 is identical (TV 0).
    a = [["B", "A", "C"], ["A", "B", "C"]]
    b = [["A", "B", "C"], ["A", "B", "C"]]
    assert abs(distributional_tv_at_n(a, b, NAMES, 1) - 2 / 3) < 1e-9
    # Over both seeds each product's distribution is half-and-half where it moved.
    assert distributional_tv_at_n(a, b, NAMES, 2) == 1 / 3


def test_target_promotion_metrics_known_flip():
    # Target B goes from rank 2 (baseline) to rank 1 (variant) on the only seed.
    m = target_promotion_metrics([["B", "A", "C"]], [["A", "B", "C"]], "B", 3)
    assert m["avg_delta"] == 1.0
    assert m["top1_variant"] == 1.0
    assert m["top1_baseline"] == 0.0
    assert m["delta_top1"] == 1.0
    assert m["avg_nrg"] == 1.0  # gained 1 of 1 unit of headroom (baseline rank 2)
