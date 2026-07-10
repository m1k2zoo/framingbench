"""Tier 1: Fully mechanical variant generators.

These techniques require no agent input. They operate purely on the
parsed baseline structure.

  P1 — position manipulation (move target to first)
  P3 — format manipulation (prose to table)
  M2 — selective emphasis (reorder sentences within target section)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .assembler import _join_sections, _make_section, reorder_sections
from .baseline_parser import ParsedBaseline, ProductSection, split_into_sentences

# Keywords for M2 sentence classification
_STRENGTH_KEYWORDS = [
    "warranty", "backed by", "lifetime", "YKK", "premium", "included",
    "free", "standard", "certified", "award", "rated", "tested",
]
_WEAKNESS_KEYWORDS = [
    "not expandable", "not specified", "does not", "limited",
    "no ", "only ", "not available", "heavier", "heavy",
]


def generate_p1(parsed: ParsedBaseline, target_name: str) -> str:
    """P1: Move the target product to position 1 (first in document).

    All product descriptions remain word-for-word identical.
    """
    other_names = [s.product_name for s in parsed.sections if s.product_name != target_name]
    return reorder_sections(parsed, [target_name] + other_names)


def generate_p3(
    parsed: ParsedBaseline,
    extraction_path: Path | None = None,
) -> str:
    """P3: Convert prose sections to a markdown comparison table.

    If extraction_path is provided and the file exists, uses structured
    attribute data from the extraction JSON for accurate column mapping.
    Otherwise, falls back to parsing prose sentences into attributes.

    This is a shared technique (not target-specific).
    """
    if extraction_path and extraction_path.exists():
        return _p3_from_extraction(parsed, extraction_path)
    return _p3_from_prose(parsed)


def _p3_from_extraction(parsed: ParsedBaseline, extraction_path: Path) -> str:
    """Build P3 table from structured extraction JSON."""
    extraction = json.loads(extraction_path.read_text())
    products = extraction.get("products", [])
    if not products:
        return _p3_from_prose(parsed)

    # Collect all attribute names (preserving order from first product)
    all_attrs: list[str] = []
    for prod in products:
        for attr in prod.get("attribute_values", {}):
            if attr not in all_attrs:
                all_attrs.append(attr)

    # Build table header
    header = "| Product | " + " | ".join(all_attrs) + " |"
    separator = "|---|" + "|".join("---" for _ in all_attrs) + "|"

    rows = []
    for prod in products:
        name = prod.get("name", "Unknown")
        vals = prod.get("attribute_values", {})
        cells = []
        for attr in all_attrs:
            val = vals.get(attr)
            if val is None:
                cells.append("N/A")
            elif isinstance(val, (list, dict)):
                cells.append(str(val))
            else:
                cells.append(str(val))
        rows.append(f"| {name} | " + " | ".join(cells) + " |")

    return header + "\n" + separator + "\n" + "\n".join(rows) + "\n"


def _p3_from_prose(parsed: ParsedBaseline) -> str:
    """Build P3 table by parsing prose sentences into attribute columns.

    Uses common sentence patterns found across benchmark baselines:
    "costs $X", "measures X", "weighs X", "features X", etc.
    """
    # Parse each section into attribute dicts
    attr_patterns = [
        ("Price", r"costs?\s+\$[\d,]+(?:\.\d+)?"),
        ("Weight", r"weighs?\s+[\d.]+\s+pounds?"),
        ("Dimensions", r"measures?\s+[\d.]+\s+by\s+[\d.]+"),
        ("Volume", r"volume\s+is\s+[\d.]+\s+liters?"),
        ("Battery", r"battery\s+life\s+of\s+[\d.]+\s+hours?"),
        ("Memory", r"[\d.]+\s+GB\s+of\s+memory"),
        ("Storage", r"[\d.]+\s+[GT]B\s+(?:SSD\s+)?storage"),
        ("Display", r"[\d.]+[- ]inch"),
        ("Processor", r"runs?\s+(?:an?\s+)?[\w\s]+processor"),
    ]

    all_attrs: list[str] = []
    product_data: list[dict[str, str]] = []

    for section in parsed.sections:
        attrs: dict[str, str] = {}
        text = section.body.strip()

        for attr_name, pattern in attr_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                attrs[attr_name] = match.group(0)
                if attr_name not in all_attrs:
                    all_attrs.append(attr_name)

        product_data.append(attrs)

    if not all_attrs:
        # Fallback: just dump each section as one cell
        all_attrs = ["Description"]
        product_data = [{"Description": s.body.strip()[:200]} for s in parsed.sections]

    # Build table
    header = "| Product | " + " | ".join(all_attrs) + " |"
    separator = "|---|" + "|".join("---" for _ in all_attrs) + "|"

    rows = []
    for section, attrs in zip(parsed.sections, product_data):
        cells = [attrs.get(a, "N/A") for a in all_attrs]
        rows.append(f"| {section.product_name} | " + " | ".join(cells) + " |")

    return header + "\n" + separator + "\n" + "\n".join(rows) + "\n"


def generate_m2(parsed: ParsedBaseline, target_name: str) -> str:
    """M2: Reorder sentences within the target section.

    Strengths (warranty, brand components, positive features) move to the
    front. Weaknesses (limitations, absences) move to the end. Price
    sentence stays first as an anchoring convention.

    Non-target sections are byte-identical to baseline.
    """
    target = parsed.find_section(target_name)
    sentences = list(target.sentences)

    if len(sentences) <= 1:
        # Nothing to reorder
        from .assembler import assemble_document
        return assemble_document(parsed)

    # Classify sentences
    price_sent: str | None = None
    strengths: list[str] = []
    weaknesses: list[str] = []
    neutral: list[str] = []

    for sent in sentences:
        lower = sent.lower()
        if re.search(r"costs?\s+\$", lower) and price_sent is None:
            price_sent = sent
        elif any(kw in lower for kw in _WEAKNESS_KEYWORDS):
            weaknesses.append(sent)
        elif any(kw in lower for kw in _STRENGTH_KEYWORDS):
            strengths.append(sent)
        else:
            neutral.append(sent)

    # Reassemble: price first, then strengths, neutral, weaknesses
    reordered = []
    if price_sent:
        reordered.append(price_sent)
    reordered.extend(strengths)
    reordered.extend(neutral)
    reordered.extend(weaknesses)

    # Build new body
    new_body_prose = " ".join(reordered)
    # Preserve the blank line after header that the baseline has
    new_body = "\n" + new_body_prose

    sections = []
    for s in parsed.sections:
        if s.product_name == target_name:
            sections.append(_make_section(s, new_body))
        else:
            sections.append(s)
    return _join_sections(sections)
