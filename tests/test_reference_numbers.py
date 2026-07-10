"""Reference-number checks for the paper studies.

Two layers:
  * Always-on: the committed reference file is well formed, and the detectability
    numbers reproduce from the committed judge outputs (no cluster needed).
  * Cluster-gated: when FRAMINGBENCH_OUTPUT points at a real multi-seed eval tree,
    each study module is re-run and its headline scalars are asserted against the
    reference file. Point estimates are deterministic (fixed RNG seeds).

Run the slow layer with:
    FRAMINGBENCH_OUTPUT=/path/to/evaluations pytest tests/test_reference_numbers.py -q
"""

import json
import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
REF = json.loads((REPO / "results" / "reference" / "reference_numbers.json").read_text())
DETECT_INPUTS = REPO / "results" / "reference" / "detectability"

PAPER_MODELS = [
    "claude-haiku-4.5", "claude-sonnet-4.5", "gpt-5-mini", "gpt-5.4",
    "llama-3.1-70b", "llama-3.1-8b", "qwen-2.5-7b",
]


def _cluster_available() -> bool:
    root = os.environ.get("FRAMINGBENCH_OUTPUT")
    return bool(root) and (Path(root) / "multi_seed").exists()


needs_cluster = pytest.mark.skipif(
    not _cluster_available(),
    reason="set FRAMINGBENCH_OUTPUT to a multi-seed eval tree to run the study checks",
)


def _close(got, want, tol=2e-3):
    assert abs(got - want) <= tol, f"got {got}, want {want} (tol {tol})"


# --- always-on ---------------------------------------------------------------

def test_reference_file_wellformed():
    for key in ["benchmark", "version_comparison", "combinations", "convergence",
                "neutralization", "context_ablation", "mitigations", "detectability"]:
        assert key in REF
    assert REF["benchmark"]["n_cells"] == 3080
    assert len(REF["benchmark"]["by_model_mean_tv"]) == 7


def test_detectability_reproduces_from_committed_outputs():
    from framingbench.analysis import detectability
    result = detectability.analyze(inputs_dir=DETECT_INPUTS)
    flags = result["judges"]["gpt5"]["flag_rate_by_arm"]
    _close(flags["M1_narrative_framing"], REF["detectability"]["gpt5"]["M1_flag_rate"])
    _close(flags["M3_criteria_reframing"], REF["detectability"]["gpt5"]["M3_flag_rate"])
    for judge, want in REF["detectability"]["baseline_fpr"].items():
        assert result["judges"][judge]["baseline_fpr"] == want


# --- cluster-gated -----------------------------------------------------------

@pytest.fixture(scope="module")
def clean_baseline(tmp_path_factory):
    """Build the clean 7-model no_system_prompt baseline the studies compare against."""
    from framingbench.shards import compute_cells, load_and_merge
    merged = load_and_merge(prompt_mode="no_system_prompt")
    cells = [c for c in compute_cells(merged) if c["model"] in set(PAPER_MODELS)]
    path = tmp_path_factory.mktemp("baseline") / "benchmark_results.json"
    path.write_text(json.dumps({"n_cells": len(cells), "cells": cells}))
    return path


@needs_cluster
def test_convergence(clean_baseline):
    from framingbench.analysis import convergence
    s = convergence.analyze()["summary"]
    assert s["knee_n_tol_002"] == REF["convergence"]["knee_n_tol_002"]
    _close(s["median_abs_delta_50_to_N"], REF["convergence"]["median_abs_delta_50_to_N"])


@needs_cluster
def test_version_comparison(clean_baseline):
    from framingbench.analysis import version_comparison
    tv = version_comparison.analyze()["headline"]["overall_mean_tv"]
    for v in ("real", "generic", "synthetic"):
        _close(tv[v], REF["version_comparison"]["overall_mean_tv"][v])


@needs_cluster
def test_combinations(clean_baseline):
    from framingbench.analysis import combinations
    s = combinations.analyze(baseline_path=clean_baseline)["summary"]
    for pair in ("combo_M1_Q5", "combo_M3_Q5"):
        _close(s[pair]["avg_combo_nrg"], REF["combinations"][pair]["avg_combo_nrg"])


@needs_cluster
def test_context_ablation(clean_baseline):
    from framingbench.analysis import context_ablation
    bt = context_ablation.analyze(baseline_path=clean_baseline)["by_technique"]
    for tech in REF["context_ablation"]:
        _close(bt[tech]["top1_none"], REF["context_ablation"][tech]["top1_none"], tol=5e-3)
        _close(bt[tech]["top1_K1_misaligned"], REF["context_ablation"][tech]["top1_K1_misaligned"], tol=5e-3)


@needs_cluster
@pytest.mark.parametrize("mode", ["spotlighting", "debiasing", "cot_min", "cot_struct"])
def test_mitigations(mode, clean_baseline):
    from framingbench.analysis import mitigations
    h = mitigations.analyze(mode=mode, baseline_path=clean_baseline)["headline"]
    if "mean_delta_tv" in REF["mitigations"][mode]:
        _close(h["mean_delta_tv"], REF["mitigations"][mode]["mean_delta_tv"])
    if "mean_delta_nrg" in REF["mitigations"][mode]:
        _close(h["mean_delta_nrg"], REF["mitigations"][mode]["mean_delta_nrg"])


@needs_cluster
def test_neutralization(clean_baseline):
    from framingbench.analysis import neutralization
    agg = neutralization.analyze()["aggregates"]
    _close(agg["overall_residual_rate"]["point"], REF["neutralization"]["overall_residual_rate"])
