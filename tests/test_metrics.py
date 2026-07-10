"""Unit tests for the ranking metrics."""

from framingbench.metrics import (
    distributional_tv_mat,
    rankings_to_matrix,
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
