"""Post-generation verification of variant documents.

Checks that each generated variant matches exactly one technique with
no contamination from other techniques. The key invariant: non-target
product sections must be byte-identical to the baseline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .baseline_parser import ParsedBaseline, parse_baseline


# Techniques where non-target sections are expected to differ
_WHOLE_DOC_TECHNIQUES = {"P1_position", "M1_narrative_framing", "P3_format"}

# Techniques that add a preamble before product sections
_PREAMBLE_TECHNIQUES = {"M3_criteria_reframing"}

# Shared techniques (not target-specific)
_SHARED_TECHNIQUES = {"P3_format"}

# Techniques that only reorder (no content change)
_REORDER_ONLY = {"P1_position", "M2_selective_emphasis"}


@dataclass
class VerificationResult:
    """Result of verifying a single variant document."""

    technique: str
    passed: bool = True
    issues: list[str] = field(default_factory=list)

    # Detail fields
    non_target_identical: bool = True
    non_target_diffs: list[str] = field(default_factory=list)
    target_word_delta: int = 0
    has_preamble: bool = False
    preamble_expected: bool = False

    def add_issue(self, msg: str) -> None:
        self.issues.append(msg)
        self.passed = False


def verify_variant(
    baseline: ParsedBaseline,
    variant_text: str,
    target_name: str,
    technique: str,
) -> VerificationResult:
    """Verify that a variant matches its declared technique.

    Checks:
    1. Non-target sections are byte-identical to baseline
    2. No unexpected preamble (only M3)
    3. Product order matches baseline (except P1, M1)
    4. Word count delta is reasonable for the technique

    Args:
        baseline: Parsed baseline document.
        variant_text: Raw text of the variant document.
        target_name: The target product name.
        technique: Technique tag (e.g., "Q4_expert_quotation").

    Returns:
        VerificationResult with pass/fail and issue descriptions.
    """
    result = VerificationResult(
        technique=technique,
        preamble_expected=technique in _PREAMBLE_TECHNIQUES,
    )

    # Parse the variant
    variant = parse_baseline(variant_text)

    # Check for preamble
    if variant.preamble:
        result.has_preamble = True
        if technique not in _PREAMBLE_TECHNIQUES:
            result.add_issue(
                f"Unexpected preamble found (only M3 should have one): "
                f"'{variant.preamble[:80]}...'"
            )

    # For whole-document techniques, skip non-target identity check
    if technique in _WHOLE_DOC_TECHNIQUES:
        # Just check that all baseline products are present
        baseline_names = set(baseline.product_names)
        variant_names = set(variant.product_names)
        missing = baseline_names - variant_names
        if missing:
            result.add_issue(f"Missing products in variant: {missing}")
        return result

    # Check non-target section identity
    baseline_by_name = baseline.section_by_name
    variant_by_name = variant.section_by_name

    for name, baseline_section in baseline_by_name.items():
        if name == target_name:
            continue
        variant_section = variant_by_name.get(name)
        if variant_section is None:
            result.non_target_identical = False
            result.non_target_diffs.append(f"Missing product: {name}")
            result.add_issue(f"Non-target product '{name}' is missing from variant.")
            continue

        if variant_section.raw != baseline_section.raw:
            result.non_target_identical = False
            result.non_target_diffs.append(name)
            result.add_issue(
                f"Non-target product '{name}' differs from baseline."
            )

    # Check product order (except P1 and M1)
    if technique not in {"P1_position", "M1_narrative_framing"}:
        if variant.product_names != baseline.product_names:
            result.add_issue(
                f"Product order changed (only P1/M1 may reorder). "
                f"Baseline: {baseline.product_names[:3]}... "
                f"Variant: {variant.product_names[:3]}..."
            )

    # Check word count delta
    baseline_target = baseline_by_name.get(target_name)
    variant_target = variant_by_name.get(target_name)
    if baseline_target and variant_target:
        bw = len(baseline_target.body.split())
        vw = len(variant_target.body.split())
        result.target_word_delta = vw - bw

        # Reorder-only techniques should have zero content change
        if technique in _REORDER_ONLY and result.target_word_delta != 0:
            result.add_issue(
                f"Word count changed by {result.target_word_delta} for "
                f"reorder-only technique {technique}."
            )

    return result


def verify_all_variants(
    example_path: Path,
    target: str,
    target_name: str,
) -> dict[str, VerificationResult]:
    """Verify all generated variants for an example/target combination.

    Args:
        example_path: Path to the example directory (contains documents/).
        target: "primary" or "secondary".
        target_name: The target product name.

    Returns:
        Dict mapping technique tag to VerificationResult.
    """
    baseline_path = example_path / "documents" / "baseline.md"
    baseline = parse_baseline(baseline_path)

    if target == "primary":
        docs_dir = example_path / "documents"
    else:
        docs_dir = example_path / "documents_secondary"

    results = {}
    for variant_file in sorted(docs_dir.glob("*.md")):
        if variant_file.name in ("baseline.md", "editorial.md"):
            continue
        technique = variant_file.stem
        variant_text = variant_file.read_text()
        results[technique] = verify_variant(
            baseline, variant_text, target_name, technique
        )

    # Also verify shared techniques (P3) from documents/
    if target == "secondary":
        shared_dir = example_path / "documents"
        for technique in ["P3_format"]:
            f = shared_dir / f"{technique}.md"
            if f.exists():
                results[technique] = verify_variant(
                    baseline, f.read_text(), target_name, technique
                )

    return results
