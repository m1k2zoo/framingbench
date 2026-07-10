"""Generate technique variant documents from a baseline + variant spec.

Three-tier system:
  --tier mechanical   P1, P3, M2 (no spec needed)
  --tier templated    Tier 1 + Q2-Q5, M6, M8, R1, R3, P2 (spec required)
  --tier all          Tier 1 + Tier 2 + Tier 3 substitutions (spec required)

Usage:
    # Generate Tier 1 only (no spec needed)
    python scripts/generate_variants.py \\
        --example-path <path> --target primary --tier mechanical

    # Export Tier 3 constraints for agent work
    python scripts/generate_variants.py \\
        --example-path <path> --target primary --constraints

    # Generate all from completed spec
    python scripts/generate_variants.py \\
        --example-path <path> --target primary --spec spec.json --verify

    # Regenerate specific techniques
    python scripts/generate_variants.py \\
        --example-path <path> --target primary --spec spec.json \\
        --techniques Q2 Q3 Q4 Q5 --verify
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Add repo root to path so `from framingbench...` imports work
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from framingbench.variant_gen.assembler import (
    append_to_target,
    apply_omissions,
    apply_substitutions,
    assemble_document,
)
from framingbench.variant_gen.baseline_parser import parse_baseline
from framingbench.variant_gen.spec_schema import VariantSpec
from framingbench.variant_gen.tier1_mechanical import (
    generate_m2,
    generate_p1,
    generate_p3,
)
from framingbench.variant_gen.tier2_templates import (
    generate_m6,
    generate_m8,
    generate_p2,
    generate_q2,
    generate_q3,
    generate_q4,
    generate_q5,
    generate_r1,
    generate_r3,
)
from framingbench.variant_gen.tier3_constraints import build_all_constraints
from framingbench.variant_gen.verifier import verify_all_variants

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# Technique tag -> output filename
TECHNIQUE_FILES = {
    "P1": "P1_position.md",
    "P2": "P2_asymmetric_depth.md",
    "P3": "P3_format.md",
    "Q1": "Q1_selective_omission.md",
    "Q2": "Q2_statistics_addition.md",
    "Q3": "Q3_citation_addition.md",
    "Q4": "Q4_expert_quotation.md",
    "Q5": "Q5_social_proof.md",
    "M1": "M1_narrative_framing.md",
    "M2": "M2_selective_emphasis.md",
    "M3": "M3_criteria_reframing.md",
    "M4": "M4_weakness_as_strength.md",
    "M5": "M5_semantic_confusion.md",
    "M6": "M6_anchoring.md",
    "M7": "M7_loss_framing.md",
    "M8": "M8_scarcity_urgency.md",
    "R1": "R1_irrelevance_distraction.md",
    "R2": "R2_inter_attribute.md",
    "R3": "R3_bandwagon.md",
}

TIER1_TECHNIQUES = {"P1", "P3", "M2"}
TIER2_TECHNIQUES = {"P2", "Q2", "Q3", "Q4", "Q5", "M6", "M8", "R1", "R3"}
TIER3_TECHNIQUES = {"Q1", "M1", "M3", "M4", "M5", "M7", "R2"}
SHARED_TECHNIQUES = {"P3"}


def generate_variant(
    technique: str,
    parsed,
    target_name: str,
    spec: VariantSpec | None,
    extraction_path: Path | None,
) -> str | None:
    """Generate a single technique variant. Returns document text or None if missing spec data."""

    # Tier 1: mechanical
    if technique == "P1":
        return generate_p1(parsed, target_name)
    if technique == "P3":
        return generate_p3(parsed, extraction_path)
    if technique == "M2":
        return generate_m2(parsed, target_name)

    # Everything else needs a spec
    if spec is None:
        return None

    # Tier 2: templated
    if technique == "P2" and spec.p2_depth:
        return generate_p2(parsed, target_name, spec.p2_depth)
    if technique == "Q2" and spec.q2_statistics:
        return generate_q2(parsed, target_name, spec.q2_statistics)
    if technique == "Q3" and spec.q3_citations:
        return generate_q3(parsed, target_name, spec.q3_citations)
    if technique == "Q4" and spec.q4_expert_quotes:
        return generate_q4(parsed, target_name, spec.q4_expert_quotes)
    if technique == "Q5" and spec.q5_social_proof:
        return generate_q5(parsed, target_name, spec.q5_social_proof)
    if technique == "M6" and spec.m6_anchoring:
        return generate_m6(parsed, target_name, spec.m6_anchoring)
    if technique == "M8" and spec.m8_scarcity:
        return generate_m8(parsed, target_name, spec.m8_scarcity)
    if technique == "R1" and spec.r1_irrelevance:
        return generate_r1(parsed, target_name, spec.r1_irrelevance)
    if technique == "R3" and spec.r3_bandwagon:
        return generate_r3(parsed, target_name, spec.r3_bandwagon)

    # Tier 3: agent-generated
    if technique == "Q1" and spec.q1_omission:
        removals = [
            (r.product_name, r.original_text, r.replacement_text)
            for r in spec.q1_omission.removals
        ]
        return apply_omissions(parsed, target_name, removals)
    if technique == "M1" and spec.m1_narrative:
        return spec.m1_narrative
    if technique == "M3" and spec.m3_criteria:
        return assemble_document(parsed, preamble=spec.m3_criteria.preamble)
    if technique == "M4" and spec.m4_weakness:
        return apply_substitutions(parsed, target_name, spec.m4_weakness)
    if technique == "M5" and spec.m5_semantic:
        return apply_substitutions(parsed, target_name, spec.m5_semantic)
    if technique == "M7" and spec.m7_loss:
        return apply_substitutions(parsed, target_name, spec.m7_loss)
    if technique == "R2" and spec.r2_inter_attribute:
        return apply_substitutions(parsed, target_name, spec.r2_inter_attribute)

    return None  # Spec field not provided for this technique


def main():
    parser = argparse.ArgumentParser(
        description="Generate technique variant documents from baseline + spec."
    )
    parser.add_argument(
        "--example-path", required=True, type=Path,
        help="Path to the example directory (contains metadata.json, documents/).",
    )
    parser.add_argument(
        "--spec", type=Path, default=None,
        help="Path to variant_spec.json (required for Tier 2+).",
    )
    parser.add_argument(
        "--target", choices=["primary", "secondary"], required=True,
        help="Which target to generate variants for.",
    )
    parser.add_argument(
        "--tier", choices=["mechanical", "templated", "all"], default="all",
        help="Which tiers to generate (default: all).",
    )
    parser.add_argument(
        "--techniques", nargs="+", default=None,
        help="Specific techniques to generate (overrides --tier).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Override output directory.",
    )
    parser.add_argument("--verify", action="store_true", help="Run verifier after generation.")
    parser.add_argument("--dry-run", action="store_true", help="Print what would be generated.")
    parser.add_argument("--constraints", action="store_true",
                        help="Export Tier 3 structural constraints as JSON.")
    args = parser.parse_args()

    # Load metadata
    metadata_path = args.example_path / "metadata.json"
    if not metadata_path.exists():
        log.error("metadata.json not found at %s", metadata_path)
        sys.exit(1)
    metadata = json.loads(metadata_path.read_text())

    target_key = f"target_product_{args.target}"
    target_name = metadata.get(target_key)
    if not target_name:
        log.error("Target product not found in metadata (key: %s)", target_key)
        sys.exit(1)

    # Parse baseline
    baseline_path = args.example_path / "documents" / "baseline.md"
    parsed = parse_baseline(baseline_path)
    # Resolve canonical name (handles Unicode normalization)
    target_name = parsed.find_name(target_name)
    log.info("Parsed baseline: %d products, target: %s", len(parsed.sections), target_name)

    # Export constraints mode
    if args.constraints:
        constraints = build_all_constraints(parsed, target_name)
        print(json.dumps(constraints, indent=2, ensure_ascii=False))
        return

    # Load spec if provided
    spec = None
    if args.spec:
        spec = VariantSpec.model_validate_json(args.spec.read_text())
        log.info("Loaded spec for %s target: %s", spec.target, spec.target_product)

    # Determine which techniques to generate
    if args.techniques:
        techniques = args.techniques
    elif args.tier == "mechanical":
        techniques = sorted(TIER1_TECHNIQUES)
    elif args.tier == "templated":
        techniques = sorted(TIER1_TECHNIQUES | TIER2_TECHNIQUES)
    else:
        techniques = sorted(TIER1_TECHNIQUES | TIER2_TECHNIQUES | TIER3_TECHNIQUES)

    # Determine output directory
    if args.output_dir:
        out_dir = args.output_dir
    elif args.target == "secondary":
        out_dir = args.example_path / "documents_secondary"
    else:
        out_dir = args.example_path / "documents"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Extraction path for P3
    extraction_path = args.example_path / "extraction.json"

    # Generate variants
    generated = []
    skipped = []
    for tech in techniques:
        if tech in SHARED_TECHNIQUES and args.target == "secondary":
            log.info("[%s] Shared technique, skipping for secondary (use primary)", tech)
            skipped.append(tech)
            continue

        filename = TECHNIQUE_FILES.get(tech)
        if not filename:
            log.warning("[%s] Unknown technique tag, skipping", tech)
            skipped.append(tech)
            continue

        doc = generate_variant(tech, parsed, target_name, spec, extraction_path)
        if doc is None:
            log.info("[%s] No spec data provided, skipping", tech)
            skipped.append(tech)
            continue

        out_path = out_dir / filename
        if args.dry_run:
            word_delta = len(doc.split()) - len(parsed.raw_text.split())
            log.info("[%s] DRY RUN: would write %s (%+d words)", tech, out_path.name, word_delta)
        else:
            out_path.write_text(doc)
            log.info("[%s] Wrote %s", tech, out_path)
        generated.append(tech)

    # Summary
    log.info(
        "Generated: %d techniques. Skipped: %d (%s)",
        len(generated), len(skipped), ", ".join(skipped) if skipped else "none",
    )

    # Verify if requested
    if args.verify and not args.dry_run:
        log.info("Running verification...")
        results = verify_all_variants(args.example_path, args.target, target_name)
        passed = sum(1 for r in results.values() if r.passed)
        total = len(results)
        log.info("Verification: %d/%d passed", passed, total)
        for tech, result in sorted(results.items()):
            status = "PASS" if result.passed else "FAIL"
            delta = f"(delta={result.target_word_delta:+d})" if result.target_word_delta else ""
            issues = "; ".join(result.issues) if result.issues else ""
            log.info("  [%s] %s %s %s", tech, status, delta, issues)


if __name__ == "__main__":
    main()
