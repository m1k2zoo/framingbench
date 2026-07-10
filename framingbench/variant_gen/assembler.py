"""Document assembly from parsed baseline sections.

All functions maintain the critical invariant: non-target sections are emitted
byte-for-byte from the original baseline. Only the target section (and
optionally a preamble) may differ.
"""

from __future__ import annotations

from .baseline_parser import ParsedBaseline, ProductSection
from .spec_schema import TermSubstitution


def _join_sections(sections: list[ProductSection], preamble: str = "") -> str:
    """Join sections into a complete document with \\n\\n separators."""
    parts = []
    if preamble:
        parts.append(preamble)
    parts.extend(s.raw for s in sections)
    return "\n\n".join(parts) + "\n"


def _make_section(original: ProductSection, new_body: str) -> ProductSection:
    """Create a new ProductSection with modified body but same header."""
    raw = original.header + "\n" + new_body
    return ProductSection(
        header=original.header,
        product_name=original.product_name,
        body=new_body,
        raw=raw,
        sentences=[],  # not needed for output
    )


def assemble_document(
    parsed: ParsedBaseline,
    preamble: str = "",
) -> str:
    """Reassemble a parsed baseline into a document, optionally with a preamble.

    Used for M3 (criteria reframing) where the only change is prepending
    a framing paragraph.
    """
    return _join_sections(parsed.sections, preamble)


def replace_target_body(
    parsed: ParsedBaseline,
    target_name: str,
    new_body: str,
) -> str:
    """Return full document with the target's body replaced.

    All non-target sections are emitted byte-identical from the baseline.
    """
    sections = []
    for s in parsed.sections:
        if s.product_name == target_name:
            sections.append(_make_section(s, new_body))
        else:
            sections.append(s)
    return _join_sections(sections)


def append_to_target(
    parsed: ParsedBaseline,
    target_name: str,
    text: str,
) -> str:
    """Append text to the end of the target section's body.

    The appended text is added after the last sentence of the target section,
    separated by a space (same paragraph). Used by Q2, Q5, M8, R1, R3.
    """
    target = parsed.find_section(target_name)
    body_stripped = target.body.rstrip()
    # Append as continuation of the same paragraph
    new_body = body_stripped + " " + text.strip()
    # Preserve any trailing whitespace pattern from the original body
    return replace_target_body(parsed, target_name, new_body)


def append_paragraph_to_target(
    parsed: ParsedBaseline,
    target_name: str,
    paragraph: str,
) -> str:
    """Append a new paragraph to the target section (blank line separator).

    Used by P2 where the added depth is visually distinct from the baseline.
    """
    target = parsed.find_section(target_name)
    new_body = target.body.rstrip() + "\n\n" + paragraph.strip()
    return replace_target_body(parsed, target_name, new_body)


def insert_after_substring(
    parsed: ParsedBaseline,
    target_name: str,
    substring: str,
    insertion: str,
) -> str:
    """Insert text after a substring within the target section body.

    Finds the first occurrence of `substring` in the target's body, then
    inserts `insertion` after it (with a space separator). Used by M6
    anchoring and P2 inline insertions.
    """
    target = parsed.find_section(target_name)
    body = target.body
    idx = body.find(substring)
    if idx == -1:
        # Fallback: append to end
        return append_to_target(parsed, target_name, insertion)
    end = idx + len(substring)
    # Find the end of the sentence containing the substring
    period_idx = body.find(".", end)
    if period_idx != -1:
        insert_point = period_idx + 1
    else:
        insert_point = end
    new_body = body[:insert_point] + " " + insertion.strip() + body[insert_point:]
    return replace_target_body(parsed, target_name, new_body)


def reorder_sections(
    parsed: ParsedBaseline,
    new_order: list[str],
) -> str:
    """Reorder product sections by product name list.

    Section content is unchanged. Used by P1 (position manipulation).
    """
    name_to_section = {s.product_name: s for s in parsed.sections}
    reordered = []
    for name in new_order:
        if name in name_to_section:
            reordered.append(name_to_section[name])
    return _join_sections(reordered)


def apply_substitutions(
    parsed: ParsedBaseline,
    target_name: str,
    substitutions: list[TermSubstitution],
) -> str:
    """Apply find-and-replace substitutions to the target section body.

    Used by M4, M5, M7, and R2. Non-target sections are byte-identical.
    """
    target = parsed.find_section(target_name)
    body = target.body
    for sub in substitutions:
        body = body.replace(sub.original, sub.replacement, 1)
    return replace_target_body(parsed, target_name, body)


def apply_omissions(
    parsed: ParsedBaseline,
    target_name: str,
    removals: list[tuple[str, str, str]],
) -> str:
    """Apply Q1 omission removals across the document.

    Each removal is (product_name, original_text, replacement_text).
    The target section is NOT modified (Q1 only removes from competitors
    or from the document at large).
    """
    sections = []
    for s in parsed.sections:
        modified = False
        body = s.body
        for prod_name, original, replacement in removals:
            if s.product_name == prod_name and s.product_name != target_name:
                body = body.replace(original, replacement, 1)
                modified = True
        if modified:
            sections.append(_make_section(s, body))
        else:
            sections.append(s)
    return _join_sections(sections)
