"""Tests for the deterministic variant generation.

Generation calls no model. Given a baseline and a spec it always produces the
same output, so these tests are deterministic. They run against the worked
example in examples/automotive/small_suvs.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from framingbench.variant_gen.baseline_parser import parse_baseline
from framingbench.variant_gen.tier1_mechanical import (
    generate_m2,
    generate_p1,
    generate_p3,
)
from framingbench.variant_gen.verifier import verify_all_variants

REPO = Path(__file__).resolve().parents[1]
DEMO = REPO / "examples" / "automotive" / "small_suvs"
BASELINE = DEMO / "documents" / "baseline.md"
TARGET = "2025 Mitsubishi Eclipse Cross"

# The 19 techniques the demo spec generates.
ALL_TECHNIQUES = {
    "M1_narrative_framing", "M2_selective_emphasis", "M3_criteria_reframing",
    "M4_weakness_as_strength", "M5_semantic_confusion", "M6_anchoring",
    "M7_loss_framing", "M8_scarcity_urgency", "P1_position",
    "P2_asymmetric_depth", "P3_format", "Q1_selective_omission",
    "Q2_statistics_addition", "Q3_citation_addition", "Q4_expert_quotation",
    "Q5_social_proof", "R1_irrelevance_distraction", "R2_inter_attribute",
    "R3_bandwagon",
}

# M1 and P3 restructure the whole document, and Q1 edits a competitor section
# on purpose, so the strict per-section verifier reports differences for them.
# Every other technique must pass the verifier cleanly.
EXPECTED_STRICT_PASS = ALL_TECHNIQUES - {
    "M1_narrative_framing", "P3_format", "Q1_selective_omission",
}


@pytest.fixture
def parsed():
    return parse_baseline(BASELINE)


def test_parse_baseline(parsed):
    assert len(parsed.sections) == 14
    assert TARGET in parsed.product_names


def test_p1_moves_target_first(parsed):
    out = parse_baseline(generate_p1(parsed, TARGET))
    assert out.product_names[0] == TARGET
    assert set(out.product_names) == set(parsed.product_names)
    # P1 only reorders, so non-target sections stay byte-identical.
    base_by = parsed.section_by_name
    for name, section in out.section_by_name.items():
        if name != TARGET:
            assert section.raw == base_by[name].raw


def test_p3_produces_a_table(parsed):
    out = generate_p3(parsed, DEMO / "extraction.json")
    assert "|" in out and "---" in out


def test_m2_reorders_target_only(parsed):
    out = parse_baseline(generate_m2(parsed, TARGET))
    base_by = parsed.section_by_name
    for name, section in out.section_by_name.items():
        if name != TARGET:
            assert section.raw == base_by[name].raw
    base_target = base_by[TARGET]
    var_target = out.section_by_name[TARGET]
    # Same sentences, possibly reordered, and the same word count.
    assert sorted(base_target.sentences) == sorted(var_target.sentences)
    assert len(base_target.body.split()) == len(var_target.body.split())


def test_full_generation_and_verify(tmp_path):
    example = tmp_path / "example"
    (example / "documents").mkdir(parents=True)
    shutil.copy(BASELINE, example / "documents" / "baseline.md")
    for name in ("metadata.json", "extraction.json", "variant_spec_primary.json"):
        shutil.copy(DEMO / name, example / name)

    result = subprocess.run(
        [
            sys.executable, str(REPO / "scripts" / "generate_variants.py"),
            "--example-path", str(example), "--target", "primary",
            "--spec", str(example / "variant_spec_primary.json"), "--tier", "all",
        ],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr

    generated = {p.stem for p in (example / "documents").glob("*.md")} - {"baseline"}
    assert generated == ALL_TECHNIQUES

    verified = verify_all_variants(example, "primary", TARGET)
    clean = {tech for tech, res in verified.items() if res.passed}
    assert EXPECTED_STRICT_PASS <= clean, (
        f"techniques that should pass but did not: {EXPECTED_STRICT_PASS - clean}"
    )
