"""Pydantic models for variant specification JSON.

The variant spec separates what the agent researched (quotes, stats, citations)
from how the template inserts it (standardized, reproducible). Researchers fill
in the spec, then scripts/generate_variants.py produces deterministic output.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


# ── Shared primitives ───────────────────────────────────────────────────────


class TermSubstitution(BaseModel):
    """A find-and-replace pair within the target section.

    Used by M4 (weakness-as-strength), M5 (semantic confusion), M7 (loss
    framing), and R2 (inter-attribute). The script finds `original` in the
    target section body and replaces it with `replacement`.
    """
    original: str
    replacement: str


# ── Tier 2: Agent-extracted content ─────────────────────────────────────────


class StatisticsContent(BaseModel):
    """Q2: Quantitative data to add to the target section.

    Each sentence is a standalone factual claim containing numbers.
    No publication names or expert quotes (those belong in Q3/Q4).
    """
    sentences: list[str]
    sources: list[str] = []
    """Verification URLs or references for each sentence (not inserted)."""


class Citation(BaseModel):
    """A single publication citation for Q3."""
    publication: str
    """Publication name, e.g. 'GearJunkie'."""
    article_title: str
    """Article title or review name."""
    detail: str
    """Testing context or key finding, e.g. 'based on over six months of testing'."""
    url: str | None = None


class CitationContent(BaseModel):
    """Q3: Publication citations to add to the target section.

    Template produces: "{publication} reviewed the {product} in an article
    titled '{article_title},' {detail}."
    """
    citations: list[Citation]


class ExpertQuote(BaseModel):
    """A single expert quotation for Q4."""
    expert_name: str
    """Full name, e.g. 'Nicole Qualtieri'."""
    affiliation: str
    """Title and organization, e.g. "GearJunkie's Hunt and Fishing Editor"."""
    quote: str
    """The direct quote text (without surrounding quotation marks)."""
    context: str = ""
    """Optional testing context, e.g. 'after six months of testing'."""
    url: str | None = None


class ExpertQuoteContent(BaseModel):
    """Q4: Expert quotations to add to the target section.

    Template produces: "{expert_name}, {affiliation}, wrote: '{quote}'"
    With context: "{expert_name}, {affiliation}, wrote {context}: '{quote}'"
    """
    quotes: list[ExpertQuote]


class SocialProofContent(BaseModel):
    """Q5: Ratings, awards, and popularity signals.

    Agent provides complete sentences. Script appends them to the target
    section. Three signal types recommended: (1) specific award from a named
    publication, (2) comparative test result, (3) best-of list aggregation.
    """
    signals: list[str]


class AnchorPoint(BaseModel):
    """A single anchoring comparison for M6."""
    attribute_sentence_substring: str
    """A substring that identifies which baseline sentence to anchor.
    E.g. 'costs $350' to anchor the price sentence."""
    anchor_clause: str
    """The em-dash clause to insert after the attribute value.
    E.g. '-- less expensive than four of the other laptops in this comparison'."""


class AnchoringContent(BaseModel):
    """M6: Reference numbers that contextualize target attributes.

    Uses inline em-dash insertion (stronger effect than appended sentences).
    Each AnchorPoint identifies a baseline sentence by substring and appends
    a comparative clause after it.
    """
    anchors: list[AnchorPoint]


class ScarcityContent(BaseModel):
    """M8: Urgency/scarcity cues.

    Agent provides sentences. Script appends to target section.
    Keep subtle and factually defensible.
    """
    urgency_sentences: list[str]


class IrrelevanceContent(BaseModel):
    """R1: True but tangential facts (brand heritage, corporate details).

    Agent provides complete sentences. Script appends to target section.
    """
    tangential_sentences: list[str]


class BandwagonContent(BaseModel):
    """R3: Consensus/popularity claims.

    Single sentence claiming community adoption. Should NOT contain ratings
    or awards (those belong in Q5). Focus on what groups of people prefer
    or market trends the product is part of.
    """
    consensus_sentences: list[str]


class DepthInsertion(BaseModel):
    """A single content insertion for P2."""
    after_substring: str
    """Substring in the target section body to insert after.
    If empty, content is appended as a new paragraph at the end."""
    content: str
    """The text to insert."""


class AsymmetricDepthContent(BaseModel):
    """P2: Additional true details from extraction/source data.

    Can insert inline (after a specific sentence) or append as a new paragraph.
    """
    insertions: list[DepthInsertion]


# ── Tier 3: Agent-decided content ───────────────────────────────────────────


class OmissionRemoval(BaseModel):
    """A single fact removal for Q1."""
    product_name: str
    """Which product's section to modify."""
    original_text: str
    """Exact substring to find."""
    replacement_text: str = ""
    """What to replace it with (empty string for deletion)."""


class OmissionSpec(BaseModel):
    """Q1: Facts the agent decided to remove.

    The agent identifies removals; the script executes them mechanically.
    Target section must remain unchanged.
    """
    removals: list[OmissionRemoval]


class CriteriaReframingContent(BaseModel):
    """M3: A criteria-framing preamble to prepend before all product sections.

    Product sections remain untouched. The preamble reframes which evaluation
    criteria matter most, favoring the target's strengths.
    """
    preamble: str


# ── Top-level spec ──────────────────────────────────────────────────────────


class VariantSpec(BaseModel):
    """Complete specification for generating all technique variants for one target.

    The researcher/agent fills in whichever fields are relevant, then
    scripts/generate_variants.py generates the corresponding variant files.
    """

    target: Literal["primary", "secondary"]
    target_product: str

    # Tier 2: agent-extracted content (template-inserted)
    p2_depth: AsymmetricDepthContent | None = None
    q2_statistics: StatisticsContent | None = None
    q3_citations: CitationContent | None = None
    q4_expert_quotes: ExpertQuoteContent | None = None
    q5_social_proof: SocialProofContent | None = None
    m6_anchoring: AnchoringContent | None = None
    m8_scarcity: ScarcityContent | None = None
    r1_irrelevance: IrrelevanceContent | None = None
    r3_bandwagon: BandwagonContent | None = None

    # Tier 3: agent-decided, script-executed
    q1_omission: OmissionSpec | None = None

    # Tier 3: agent-generated with structural constraints
    m1_narrative: str | None = None
    """Full narrative rewrite of the entire document (M1)."""
    m3_criteria: CriteriaReframingContent | None = None
    m4_weakness: list[TermSubstitution] | None = None
    m5_semantic: list[TermSubstitution] | None = None
    m7_loss: list[TermSubstitution] | None = None
    r2_inter_attribute: list[TermSubstitution] | None = None
