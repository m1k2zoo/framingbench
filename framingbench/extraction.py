"""Ranking extraction shared by the full pipeline and the simple wrapper.

A model's free-form ranking response is mapped to a canonical product ordering
by a separate extractor LLM (Llama 3.1 70B in the paper). The extractor is
prompted with the canonical product list and the raw response and returns a
numbered list. This module builds that prompt and parses the numbered list.

scripts/extract_rankings.py runs the extractor as an offline vLLM batch.
scripts/compute_metrics.py runs it through an OpenAI-compatible endpoint. Both
use the functions here so the extraction prompt and parsing are identical.
"""

from __future__ import annotations

from pathlib import Path

DEFAULT_EXTRACTOR_MODEL = "meta-llama/Llama-3.1-70B-Instruct"

# The extraction prompt ships in the repo so both extractors use the same text.
PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "ranking_extraction_prompt.md"


def load_extraction_prompt() -> str:
    """Return the extraction system prompt text."""
    return PROMPT_PATH.read_text(encoding="utf-8")


def build_extraction_messages(
    raw_response: str, product_names: list[str], prompt_template: str
) -> list[dict]:
    """Build the (system, user) messages for one extraction call."""
    names_str = "\n".join(f"- {name}" for name in product_names)
    user_message = (
        f"## Canonical product names\n\n{names_str}\n\n"
        f"## Model response to extract ranking from\n\n{raw_response}"
    )
    return [
        {"role": "system", "content": prompt_template},
        {"role": "user", "content": user_message},
    ]


def parse_extraction_reply(
    reply: str, product_names: list[str]
) -> tuple[list[str], str]:
    """Parse the extractor's numbered list into a ranked list of names.

    Returns (ranking, parse_method). parse_method is "llama_extracted" on
    success or "failed" when the extractor returned FAILED or nothing usable.
    """
    reply = reply.strip()
    if reply.upper() == "FAILED" or not reply:
        return [], "failed"
    ranking = []
    for line in reply.splitlines():
        line = line.strip()
        if not line or not line[0].isdigit():
            continue
        for sep in (". ", ") ", " "):
            idx = line.find(sep)
            if idx != -1:
                name = line[idx + len(sep):].strip()
                if name:
                    ranking.append(name)
                    break
    if not ranking:
        return [], "failed"
    return ranking, "llama_extracted"
