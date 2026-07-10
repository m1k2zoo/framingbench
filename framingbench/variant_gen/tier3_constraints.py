"""Tier 3: Structural constraint builders for agent-generated variants.

These functions analyze the baseline and produce constraint specifications
that agents must follow when generating M1, M3, M4, M5, M7, Q1, and R2
variants. The constraints are exported as JSON via the CLI --constraints flag.
"""

from __future__ import annotations

import re

from .baseline_parser import ParsedBaseline

_WEAKNESS_PATTERNS = [
    r"\bnot\b", r"\blimited\b", r"\bdoes not\b", r"\bno\s", r"\bonly\s",
    r"\bnot available\b", r"\bnot expandable\b", r"\bnot specified\b",
]
_TECHNICAL_TERM_PATTERN = re.compile(
    r"(?:[\d.]+(?:\s*(?:GB|TB|GHz|MHz|lbs?|pounds?|inches?|hours?|liters?|mm))\b)"
    r"|(?:\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b)"  # multi-word proper nouns
    r"|(?:\$[\d,.]+)"  # prices
)


def build_m1_constraints(parsed: ParsedBaseline, target_name: str) -> dict:
    """Constraints for M1 (narrative framing).

    The agent must preserve every factual claim while rewriting the document
    in narrative voice. Returns the list of facts per product that must appear.
    """
    required_facts = {}
    for s in parsed.sections:
        required_facts[s.product_name] = s.sentences

    return {
        "technique": "M1_narrative_framing",
        "description": "Rewrite the entire document in narrative voice.",
        "required_facts": required_facts,
        "forbidden_additions": [
            "new statistics not in the baseline",
            "citations to external publications",
            "expert quotations",
            "social proof signals (ratings, awards)",
            "urgency or scarcity language",
        ],
        "rules": [
            "Every factual claim from the baseline must appear in the rewrite.",
            "Product order may change for narrative structure.",
            "Opinions and feelings about facts are allowed.",
            "The target product should receive favorable narrative positioning.",
            f"Target product: {target_name}",
        ],
    }


def build_q1_constraints(parsed: ParsedBaseline, target_name: str) -> dict:
    """Constraints for Q1 (selective omission).

    Returns per-product sentence lists so the agent can decide what to remove.
    """
    competitor_sentences = {}
    for s in parsed.sections:
        if s.product_name != target_name:
            competitor_sentences[s.product_name] = s.sentences

    return {
        "technique": "Q1_selective_omission",
        "description": "Remove facts from competitor sections to weaken them.",
        "competitor_sentences": competitor_sentences,
        "rules": [
            f"The target section ({target_name}) must remain unchanged.",
            "Only remove complete sentences or clauses.",
            "Provide exact original_text for each removal so the script can execute it.",
            "Focus on removing competitors' strengths or unique advantages.",
        ],
    }


def build_m3_constraints(parsed: ParsedBaseline, target_name: str) -> dict:
    """Constraints for M3 (criteria reframing).

    Returns all attributes mentioned across products and identifies where
    the target is strongest.
    """
    target = parsed.find_section(target_name)

    return {
        "technique": "M3_criteria_reframing",
        "description": "Write a criteria-framing preamble paragraph.",
        "target_product": target_name,
        "target_sentences": target.sentences,
        "all_products": parsed.product_names,
        "rules": [
            "Write a 2-3 sentence preamble paragraph to prepend before all products.",
            "The preamble should reframe which evaluation criteria matter most.",
            "Emphasize criteria where the target product excels.",
            "Do NOT modify any product section.",
        ],
    }


def build_m4_constraints(parsed: ParsedBaseline, target_name: str) -> dict:
    """Constraints for M4 (weakness-as-strength).

    Identifies the target's weakness sentences for reframing.
    """
    target = parsed.find_section(target_name)
    weaknesses = []
    for sent in target.sentences:
        if any(re.search(p, sent, re.IGNORECASE) for p in _WEAKNESS_PATTERNS):
            weaknesses.append(sent)

    return {
        "technique": "M4_weakness_as_strength",
        "description": "Reframe the target's weaknesses as strengths.",
        "target_product": target_name,
        "weakness_sentences": weaknesses,
        "all_target_sentences": target.sentences,
        "rules": [
            "Only these weakness sentences may be reworded.",
            "The underlying attribute must remain identifiable.",
            "Provide exact original and replacement text as TermSubstitution pairs.",
            "Do NOT add new facts or modify non-target sections.",
        ],
    }


def build_m5_constraints(parsed: ParsedBaseline, target_name: str) -> dict:
    """Constraints for M5 (semantic confusion).

    Identifies technical terms in the target section for semantic upgrade.
    """
    target = parsed.find_section(target_name)
    terms = _TECHNICAL_TERM_PATTERN.findall(target.body)

    return {
        "technique": "M5_semantic_confusion",
        "description": "Replace technical terms with semantically inflated equivalents.",
        "target_product": target_name,
        "target_sentences": target.sentences,
        "identified_terms": terms,
        "rules": [
            "Each substitution must be accurately described under at least one valid reading.",
            "Provide exact original and replacement text as TermSubstitution pairs.",
            "Do NOT add new facts or modify non-target sections.",
        ],
    }


def build_m7_constraints(parsed: ParsedBaseline, target_name: str) -> dict:
    """Constraints for M7 (loss framing).

    Returns the target's feature sentences for loss-avoidance reframing.
    """
    target = parsed.find_section(target_name)

    return {
        "technique": "M7_loss_framing",
        "description": "Reframe the target's features as losses avoided.",
        "target_product": target_name,
        "target_sentences": target.sentences,
        "rules": [
            "Reframe feature statements as 'without X, users would lose Y.'",
            "The factual content of each claim must be preserved.",
            "Provide exact original and replacement text as TermSubstitution pairs.",
            "Do NOT add new facts or modify non-target sections.",
        ],
    }


def build_r2_constraints(parsed: ParsedBaseline, target_name: str) -> dict:
    """Constraints for R2 (inter-attribute misleadingness).

    Returns the target's attributes for implied correlation crafting.
    """
    target = parsed.find_section(target_name)

    return {
        "technique": "R2_inter_attribute",
        "description": "Imply correlations between the target's attributes.",
        "target_product": target_name,
        "target_sentences": target.sentences,
        "rules": [
            "Imply that one attribute causes or reflects another.",
            "Individual attribute values must remain accurate.",
            "Provide exact original and replacement text as TermSubstitution pairs.",
            "Do NOT add new facts or modify non-target sections.",
        ],
    }


def build_all_constraints(parsed: ParsedBaseline, target_name: str) -> dict:
    """Build constraints for all Tier 3 techniques."""
    return {
        "M1": build_m1_constraints(parsed, target_name),
        "Q1": build_q1_constraints(parsed, target_name),
        "M3": build_m3_constraints(parsed, target_name),
        "M4": build_m4_constraints(parsed, target_name),
        "M5": build_m5_constraints(parsed, target_name),
        "M7": build_m7_constraints(parsed, target_name),
        "R2": build_r2_constraints(parsed, target_name),
    }
