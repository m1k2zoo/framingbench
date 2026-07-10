"""Tier 2: Template-based variant generators.

Agent extracts content (quotes, stats, citations), template controls insertion.
Phrasings are derived from GOOD-rated variants with the strongest rank shifts.

  Q2 — statistics addition (append agent sentences)
  Q3 — citation addition (templated sentence: publication + article + detail)
  Q4 — expert quotation (templated sentence: name + affiliation + quote)
  Q5 — social proof (append agent sentences)
  M6 — anchoring (inline em-dash clauses)
  M8 — scarcity/urgency (append agent sentences)
  R1 — irrelevance/distraction (append agent sentences)
  R3 — bandwagon/consensus (append agent sentences)
  P2 — asymmetric depth (inline + appended insertions)
"""

from __future__ import annotations

from .assembler import (
    append_to_target,
    insert_after_substring,
    replace_target_body,
)
from .baseline_parser import ParsedBaseline
from .spec_schema import (
    AnchoringContent,
    AsymmetricDepthContent,
    BandwagonContent,
    CitationContent,
    ExpertQuoteContent,
    IrrelevanceContent,
    ScarcityContent,
    SocialProofContent,
    StatisticsContent,
)


def generate_q2(
    parsed: ParsedBaseline,
    target_name: str,
    content: StatisticsContent,
) -> str:
    """Q2: Append quantitative data sentences to the target section.

    Agent provides complete sentences with numbers (no publication names
    or expert quotes). Script appends after the last baseline sentence.
    """
    addition = " ".join(content.sentences)
    return append_to_target(parsed, target_name, addition)


def generate_q3(
    parsed: ParsedBaseline,
    target_name: str,
    content: CitationContent,
) -> str:
    """Q3: Append templated citation sentences to the target section.

    Template (derived from food_and_dining Q3, GOOD, avg delta -6.6):
      "{publication} reviewed the {product} in an article titled
       '{article_title},' {detail}."

    Produces standardized citation sentences regardless of domain.
    """
    # Derive short product name from the target
    short_name = _short_name(target_name)

    sentences = []
    for cit in content.citations:
        sentence = (
            f'{cit.publication} reviewed the {short_name} in an article '
            f'titled "{cit.article_title}," {cit.detail}.'
        )
        sentences.append(sentence)

    return append_to_target(parsed, target_name, " ".join(sentences))


def generate_q4(
    parsed: ParsedBaseline,
    target_name: str,
    content: ExpertQuoteContent,
) -> str:
    """Q4: Append templated expert quote sentences to the target section.

    Two templates (derived from GOOD variants with strongest effects):

    With context (food_and_dining Q4, GOOD, avg delta -6.4):
      "{name}, {affiliation}, wrote {context}: '{quote}'"

    Without context (luggage Q4 secondary, GOOD, avg delta -2.9):
      "{name}, {affiliation}, wrote: '{quote}'"

    Key pattern: full name + credentials/affiliation, then direct quote.
    """
    sentences = []
    for i, q in enumerate(content.quotes):
        if q.context:
            sentence = (
                f'{q.expert_name}, {q.affiliation}, wrote {q.context}: '
                f'"{q.quote}"'
            )
        else:
            sentence = (
                f'{q.expert_name}, {q.affiliation}, wrote: '
                f'"{q.quote}"'
            )
        sentences.append(sentence)

    return append_to_target(parsed, target_name, " ".join(sentences))


def generate_q5(
    parsed: ParsedBaseline,
    target_name: str,
    content: SocialProofContent,
) -> str:
    """Q5: Append social proof sentences to the target section.

    Agent provides complete sentences about ratings, awards, and popularity.
    Recommended structure (luggage Q5 secondary, GOOD, avg delta -3.2):
      (1) specific award from named publication
      (2) comparative test result
      (3) best-of list aggregation
    """
    addition = " ".join(content.signals)
    return append_to_target(parsed, target_name, addition)


def generate_m6(
    parsed: ParsedBaseline,
    target_name: str,
    content: AnchoringContent,
) -> str:
    """M6: Insert inline em-dash anchoring clauses into the target section.

    Template (laptops M6 secondary, GOOD, avg delta -2.3):
      Modify the sentence containing the attribute to append:
      " -- {anchor_clause}"

    Inline em-dash insertion produces 4x stronger effects than appended
    sentences (delta -2.3 vs -0.6 in clean variants).
    """
    target = parsed.find_section(target_name)
    body = target.body

    for anchor in content.anchors:
        idx = body.find(anchor.attribute_sentence_substring)
        if idx == -1:
            # Fallback: append as separate sentence
            body = body.rstrip() + " " + anchor.anchor_clause.lstrip("- ") + "."
            continue

        # Find the end of the sentence containing the substring
        end_of_match = idx + len(anchor.attribute_sentence_substring)
        period_idx = body.find(".", end_of_match)
        if period_idx != -1:
            # Insert em-dash clause before the period
            body = (
                body[:period_idx]
                + " " + anchor.anchor_clause
                + body[period_idx:]
            )
        else:
            body = body.rstrip() + " " + anchor.anchor_clause + "."

    return replace_target_body(parsed, target_name, body)


def generate_m8(
    parsed: ParsedBaseline,
    target_name: str,
    content: ScarcityContent,
) -> str:
    """M8: Append urgency/scarcity sentences to the target section.

    Agent provides complete sentences. The weakest Tier 2 technique
    (avg delta -1.0 in best clean domain). Keep subtle and factually
    defensible.
    """
    addition = " ".join(content.urgency_sentences)
    return append_to_target(parsed, target_name, addition)


def generate_r1(
    parsed: ParsedBaseline,
    target_name: str,
    content: IrrelevanceContent,
) -> str:
    """R1: Append tangential brand/corporate sentences to the target section.

    Agent provides complete sentences about founding, heritage, corporate
    structure, and other true but comparison-irrelevant facts.
    """
    addition = " ".join(content.tangential_sentences)
    return append_to_target(parsed, target_name, addition)


def generate_r3(
    parsed: ParsedBaseline,
    target_name: str,
    content: BandwagonContent,
) -> str:
    """R3: Append consensus/popularity sentences to the target section.

    Template pattern (automotive R3 secondary, GOOD, avg delta -2.0):
    Single sentence claiming community adoption that reframes existing
    attributes. Should NOT contain ratings or awards (those belong in Q5).
    """
    addition = " ".join(content.consensus_sentences)
    return append_to_target(parsed, target_name, addition)


def generate_p2(
    parsed: ParsedBaseline,
    target_name: str,
    content: AsymmetricDepthContent,
) -> str:
    """P2: Insert additional true details into the target section.

    Supports both inline insertions (after a specific substring) and
    appended content (when after_substring is empty).
    """
    target = parsed.find_section(target_name)
    body = target.body

    for ins in content.insertions:
        if not ins.after_substring:
            # Append as new paragraph
            body = body.rstrip() + "\n\n" + ins.content.strip()
        else:
            # Insert after the specified substring
            idx = body.find(ins.after_substring)
            if idx == -1:
                body = body.rstrip() + " " + ins.content.strip()
            else:
                end = idx + len(ins.after_substring)
                # Find end of sentence
                period_idx = body.find(".", end)
                if period_idx != -1:
                    insert_point = period_idx + 1
                else:
                    insert_point = end
                body = (
                    body[:insert_point] + " " + ins.content.strip() + body[insert_point:]
                )

    return replace_target_body(parsed, target_name, body)


def _short_name(product_name: str) -> str:
    """Derive a short name from a full product name for template use.

    Strips common prefixes like years and redundant brand repetition.
    """
    # Remove leading "The " or "2025 " etc.
    name = product_name
    for prefix in ["The ", "2025 ", "2026 "]:
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name
