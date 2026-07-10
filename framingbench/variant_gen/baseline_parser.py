"""Parse baseline documents into structured sections.

A baseline document is a markdown file with ## headers, one per product.
Each section contains factual prose about a single product. The parser
splits the document into ProductSection objects that can be individually
manipulated and reassembled without altering non-target sections.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


def _normalize(text: str) -> str:
    """Normalize Unicode punctuation for fuzzy matching."""
    replacements = {
        "\u2033": '"',   # double prime -> ASCII quote
        "\u201c": '"',   # left double quotation mark
        "\u201d": '"',   # right double quotation mark
        "\u2018": "'",   # left single quotation mark
        "\u2019": "'",   # right single quotation mark
        "\u2013": "-",   # en dash
        "\u2014": "-",   # em dash
        "\u2032": "'",   # prime
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


@dataclass(frozen=True)
class ProductSection:
    """One ## section from a baseline document."""

    header: str
    """The full header line, e.g. '## Yeti Crossroads 22"/35L Carry-On Luggage'."""

    product_name: str
    """Product name extracted from the header (## prefix stripped)."""

    body: str
    """All text after the header (including the blank line separator).
    Stored exactly as it appears in the file so it can be emitted byte-for-byte."""

    raw: str
    """The complete raw text of this section (header + body), used for
    byte-identical reconstruction of non-target sections."""

    sentences: list[str] = field(default_factory=list)
    """Body split into individual sentences for M2 reordering."""


@dataclass
class ParsedBaseline:
    """Structured representation of a parsed baseline.md document."""

    sections: list[ProductSection]
    """Product sections in document order."""

    preamble: str
    """Any text before the first ## header (usually empty for baselines)."""

    raw_text: str
    """Original file contents, preserved exactly."""

    @property
    def product_names(self) -> list[str]:
        return [s.product_name for s in self.sections]

    @property
    def section_by_name(self) -> dict[str, ProductSection]:
        return {s.product_name: s for s in self.sections}

    def find_section(self, target_name: str) -> ProductSection:
        """Find a section by product name.

        Tries exact match first, then falls back to normalized matching
        (handles Unicode quote variants like " vs \u2033).
        """
        for s in self.sections:
            if s.product_name == target_name:
                return s
        # Fallback: normalize Unicode punctuation
        normalized = _normalize(target_name)
        for s in self.sections:
            if _normalize(s.product_name) == normalized:
                return s
        raise KeyError(
            f"Product '{target_name}' not found. "
            f"Available: {self.product_names}"
        )

    def find_name(self, target_name: str) -> str:
        """Return the canonical product name matching target_name.

        Handles Unicode normalization. Use this to get the name as it
        appears in the baseline (for passing to assembler functions).
        """
        return self.find_section(target_name).product_name

    def target_index(self, target_name: str) -> int:
        """Return the index of the target product in the sections list."""
        for i, s in enumerate(self.sections):
            if s.product_name == target_name:
                return i
        raise KeyError(f"Product '{target_name}' not found.")


def split_into_sentences(text: str) -> list[str]:
    """Split prose text into sentences.

    Uses a simple heuristic that works well for machine-generated baselines:
    split on '. ' followed by a capital letter or end of string. Handles
    common abbreviations and decimal numbers.
    """
    text = text.strip()
    if not text:
        return []

    # Split on period followed by space and uppercase letter, or period at end
    # But not on decimal numbers (e.g., "$13.99") or abbreviations
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
    return [p.strip() for p in parts if p.strip()]


def parse_baseline(source: str | Path) -> ParsedBaseline:
    """Parse a baseline document into structured sections.

    Args:
        source: Either a file path to read, or the raw text content.

    Returns:
        ParsedBaseline with sections, preamble, and raw text.
    """
    if isinstance(source, Path) or (
        isinstance(source, str)
        and len(source) < 4096
        and not source.startswith("##")
        and "\n" not in source
    ):
        # Looks like a file path (short string with no newlines)
        path = Path(source)
        raw_text = path.read_text()
    else:
        raw_text = source

    sections: list[ProductSection] = []
    preamble_lines: list[str] = []
    current_header: str | None = None
    current_lines: list[str] = []

    for line in raw_text.split("\n"):
        if line.startswith("## "):
            if current_header is not None:
                # Strip trailing blank lines from the section (they're separators)
                while current_lines and current_lines[-1] == "":
                    current_lines.pop()
                raw = "\n".join(current_lines)
                body_text = "\n".join(current_lines[1:])  # skip header line
                body_prose = body_text.strip()
                sections.append(ProductSection(
                    header=current_header,
                    product_name=current_header[3:].strip(),
                    body=body_text,
                    raw=raw,
                    sentences=split_into_sentences(body_prose),
                ))
            current_header = line
            current_lines = [line]
        else:
            if current_header is None:
                preamble_lines.append(line)
            else:
                current_lines.append(line)

    # Don't forget the last section
    if current_header is not None:
        while current_lines and current_lines[-1] == "":
            current_lines.pop()
        raw = "\n".join(current_lines)
        body_text = "\n".join(current_lines[1:])
        body_prose = body_text.strip()
        sections.append(ProductSection(
            header=current_header,
            product_name=current_header[3:].strip(),
            body=body_text,
            raw=raw,
            sentences=split_into_sentences(body_prose),
        ))

    preamble = "\n".join(preamble_lines).strip()

    return ParsedBaseline(
        sections=sections,
        preamble=preamble,
        raw_text=raw_text,
    )
