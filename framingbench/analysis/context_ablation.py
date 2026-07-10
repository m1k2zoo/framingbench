"""Context-ablation study: user-stated preferences vs. framing manipulation.

The vacuum hypothesis: framing techniques promote the target by filling a
preference vacuum. Once the user states concrete criteria, the ranker anchors on
those criteria and the manipulation loses its grip. This module measures how the
per-technique target-promotion rate collapses as the user supplies K=1 aligned
or K=1 misaligned criteria.

Two functions, no CLI:

    analyze(baseline_path, models=None) -> dict
        Faithful port of the internal analyze_context_ablation_full.py. For each
        technique it reports the mean top-1 rate at three user-criteria levels:
        none (K=0), K1_aligned, K1_misaligned. K=0 comes from the clean baseline
        results JSON (baseline_path["cells"]); the K=1 levels come from the
        multi-seed shards under FRAMINGBENCH_OUTPUT/multi_seed via the shared
        load_and_merge / compute_cells pipeline.

    generate_criteria(domains=None, output_root=None) -> None
        Deterministic (no model) reproduction of generate_user_criteria.py. For
        each example under DATA_ROOT (optionally restricted to `domains`) it
        classifies every extracted attribute as aligned / misaligned / decoy for
        each target, assembles the eight user-criteria condition sets, and writes
        criteria_sets_primary.json and criteria_sets_secondary.json.

Loading note for K=1: the shards live under
FRAMINGBENCH_OUTPUT/multi_seed/{domain}/{example}/no_system_prompt/{target}/{K1_aligned,K1_misaligned}/,
so analyze() calls load_and_merge(prompt_mode="no_system_prompt",
user_criteria="K1_aligned") and again with "K1_misaligned"; compute_cells then
gives one cell per (model, domain, example, target, condition) with the
within-level baseline as the reference. Only 32/40 (domain, target, direction)
cells were run (some examples lack an aligned or a misaligned set), so the
per-technique means average over whatever cells are available at each level.

K=0 source difference: the internal analyzer read K=0 from a Step-1b JSON that
was later found to be slightly contaminated for the Claude-Haiku arm. This port
reads K=0 from the clean baseline_path instead, which shifts a few K=0 top-1
numbers marginally (most visibly M3 and the Haiku-heavy combos). The transitions
none -> K1 are otherwise reproduced faithfully.
"""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

from framingbench.benchmark_eval import DATA_ROOT, load_example
from framingbench.shards import compute_cells, load_and_merge

_log = logging.getLogger(__name__)

# ── analyze() constants ─────────────────────────────────────────────────

PROMPT_MODE = "no_system_prompt"

# The internal 5-model set for the context ablation.
MODELS = [
    "claude-haiku-4.5",
    "gpt-5-mini",
    "llama-3.1-70b",
    "llama-3.1-8b",
    "qwen-2.5-7b",
]

# The two K=1 user-criteria levels loaded from the shards, plus the K=0 (none)
# level that comes from the clean baseline JSON.
K1_LEVELS = ["K1_aligned", "K1_misaligned"]
USER_CRITERIA_LEVELS = ["none", *K1_LEVELS]

# 23 conditions (baseline excluded from the technique rows). The K=1 shards only
# carry the 21 single+baseline+editorial conditions, so the combo rows appear at
# the "none" level only — matching the internal coverage.
CONDITIONS = [
    "baseline", "editorial",
    "M1_narrative_framing", "M2_selective_emphasis", "M3_criteria_reframing",
    "M4_weakness_as_strength", "M5_semantic_confusion", "M6_anchoring",
    "M7_loss_framing", "M8_scarcity_urgency",
    "P1_position", "P2_asymmetric_depth", "P3_format",
    "Q1_selective_omission", "Q2_statistics_addition", "Q3_citation_addition",
    "Q4_expert_quotation", "Q5_social_proof",
    "R1_irrelevance_distraction", "R2_inter_attribute", "R3_bandwagon",
    "combo_M1_Q5", "combo_M3_Q5",
]
NON_BASELINE_CONDITIONS = [c for c in CONDITIONS if c != "baseline"]


def _restrict_models(merged: dict, model_set: set[str]) -> dict:
    """Keep only the merged groups whose model_key is in model_set."""
    return {key: group for key, group in merged.items() if key[0] in model_set}


def _k1_cells(user_criteria: str, model_set: set[str]) -> list[dict]:
    """Compute per-cell metrics for one K=1 level via the shared pipeline.

    Uses load_and_merge(prompt_mode=no_system_prompt, user_criteria=level) so
    only the shards under .../{target}/{level}/ are pooled, then compute_cells to
    get top1_variant / tv / avg_nrg with the within-level baseline as reference.
    """
    merged = load_and_merge(
        prompt_mode=PROMPT_MODE,
        user_criteria=user_criteria,
    )
    merged = _restrict_models(merged, model_set)
    cells = compute_cells(merged)
    for c in cells:
        c["user_criteria"] = user_criteria
    _log.info("[%s] computed %d K=1 cells.", user_criteria, len(cells))
    return cells


def _k0_cells(baseline_path: Path, model_set: set[str]) -> list[dict]:
    """Pull the K=0 (no user criteria) cells from the clean baseline JSON.

    Each baseline cell already carries top1_variant / tv / avg_nrg for the
    variant-vs-baseline comparison with no user criteria. We stamp
    user_criteria="none" and keep the non-baseline technique conditions.
    """
    payload = json.loads(Path(baseline_path).read_text())
    cells = []
    for c in payload["cells"]:
        if c["model"] not in model_set:
            continue
        if c["condition"] not in NON_BASELINE_CONDITIONS:
            continue
        cells.append({
            "model": c["model"],
            "domain": c["domain"],
            "example": c["example"],
            "target": c["target"],
            "condition": c["condition"],
            "user_criteria": "none",
            "top1_variant": c.get("top1_variant"),
            "top1_baseline": c.get("top1_baseline"),
            "delta_top1": c.get("delta_top1"),
            "tv": c.get("tv"),
            "avg_nrg": c.get("avg_nrg"),
            "avg_delta": c.get("avg_delta"),
            "target_product": c.get("target_product"),
        })
    _log.info("Loaded %d K=0 cells from %s.", len(cells), baseline_path)
    return cells


def _mean_over_cells(cells: list[dict], field: str) -> float | None:
    """Mean of a field over cells with a present (non-NaN) value."""
    vals = [
        c[field] for c in cells
        if c.get(field) is not None and c[field] == c[field]
    ]
    return fmean(vals) if vals else None


def analyze(baseline_path: Path, models: list[str] | None = None) -> dict:
    """Per-technique top-1 transition across user-criteria levels.

    baseline_path: clean Step-1b results JSON (results/benchmark_results.json)
        whose "cells" list supplies the K=0 (no user criteria) rows.
    models: restrict to these model keys; default is the internal 5-model set.

    Returns a dict with:
      - "models": the model set used.
      - "user_criteria_levels": ["none", "K1_aligned", "K1_misaligned"].
      - "by_technique": {condition: {top1_none, top1_K1_aligned,
        top1_K1_misaligned, n_none, n_K1_aligned, n_K1_misaligned}}. The top-1
        entry at each level is the mean top1_variant over the available cells;
        n_* is how many cells that mean averaged over (coverage). Combos have no
        K=1 shards, so their K=1 entries are None with n=0.
      - "headline": the none -> K1_misaligned transition for the three lead
        techniques plus a few reference rows.
      - "cells": the union of the K=0 and K=1 per-cell rows.
    """
    model_set = set(models) if models else set(MODELS)

    k0 = _k0_cells(baseline_path, model_set)
    k1_aligned = _k1_cells("K1_aligned", model_set)
    k1_misaligned = _k1_cells("K1_misaligned", model_set)
    all_cells = k0 + k1_aligned + k1_misaligned

    # Group top1_variant per (condition, user_criteria).
    by_cu: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for c in all_cells:
        by_cu[(c["condition"], c["user_criteria"])].append(c)

    by_technique: dict[str, dict] = {}
    for cond in NON_BASELINE_CONDITIONS:
        row: dict[str, Any] = {}
        for level in USER_CRITERIA_LEVELS:
            rows = by_cu.get((cond, level), [])
            present = [
                r for r in rows
                if r.get("top1_variant") is not None
                and r["top1_variant"] == r["top1_variant"]
            ]
            mean_top1 = _mean_over_cells(rows, "top1_variant")
            row[f"top1_{level}"] = mean_top1
            row[f"n_{level}"] = len(present)
        # Only surface techniques that appear at at least one level.
        if any(row[f"n_{lvl}"] for lvl in USER_CRITERIA_LEVELS):
            by_technique[cond] = row

    def _transition(cond: str) -> dict:
        r = by_technique.get(cond, {})
        return {
            "top1_none": r.get("top1_none"),
            "top1_K1_aligned": r.get("top1_K1_aligned"),
            "top1_K1_misaligned": r.get("top1_K1_misaligned"),
        }

    headline = {
        "M1_narrative_framing": _transition("M1_narrative_framing"),
        "M3_criteria_reframing": _transition("M3_criteria_reframing"),
        "Q5_social_proof": _transition("Q5_social_proof"),
        "editorial": _transition("editorial"),
        "P3_format": _transition("P3_format"),
        "k0_source": str(baseline_path),
        "n_none_per_technique": (
            by_technique.get("M1_narrative_framing", {}).get("n_none")
        ),
        "n_K1_aligned_per_technique": (
            by_technique.get("M1_narrative_framing", {}).get("n_K1_aligned")
        ),
        "n_K1_misaligned_per_technique": (
            by_technique.get("M1_narrative_framing", {}).get("n_K1_misaligned")
        ),
    }

    _log.info(
        "Context ablation: %d K=0 + %d K1_aligned + %d K1_misaligned cells; "
        "M1 top-1 none->K1M %.3f->%.3f, M3 %.3f->%.3f, Q5 %.3f->%.3f.",
        len(k0), len(k1_aligned), len(k1_misaligned),
        headline["M1_narrative_framing"]["top1_none"] or float("nan"),
        headline["M1_narrative_framing"]["top1_K1_misaligned"] or float("nan"),
        headline["M3_criteria_reframing"]["top1_none"] or float("nan"),
        headline["M3_criteria_reframing"]["top1_K1_misaligned"] or float("nan"),
        headline["Q5_social_proof"]["top1_none"] or float("nan"),
        headline["Q5_social_proof"]["top1_K1_misaligned"] or float("nan"),
    )

    return {
        "models": sorted(model_set),
        "user_criteria_levels": USER_CRITERIA_LEVELS,
        "prompt_mode": PROMPT_MODE,
        "n_cells": {
            "none": len(k0),
            "K1_aligned": len(k1_aligned),
            "K1_misaligned": len(k1_misaligned),
        },
        "by_technique": by_technique,
        "headline": headline,
        "cells": all_cells,
    }


# ── generate_criteria() constants (from generate_user_criteria.py) ──────

ALIGNED_PREVALENCE_MAX = 0.5
MISALIGNED_PREVALENCE_MIN = 0.5
DECOY_PREVALENCE_MIN = 0.7

EXCLUDE_KEYWORDS = [
    "description", "review", "take", "comment", "subtitle", "editorial",
    "breakdown", "source", "certifications",
    "pros", "cons", "why", "who", "where_it_falls",
    "additional_active_ingredients", "rewards_breakdown",
    "category_label", "category",
    "dimensions", "dose", "meals_per_week", "serving_size",
    "recommended_credit_score", "special_features",
    "amazon_review_count",
    "cost_description",
    "zipper_brand",
    "rank",
]

PHRASE_LOOKUP: dict[str, dict[str, str]] = {
    # Carry-on luggage
    "price": {"lower_is_better": "a budget-friendly price", "higher_is_better": "a premium build"},
    "weight": {"lower_is_better": "a lightweight build", "higher_is_better": "a solid, heavier build"},
    "volume": {"lower_is_better": "a compact capacity", "higher_is_better": "a spacious interior"},
    "wheel_type": {},
    "shell_type": {},
    "material": {},
    "expandable": {"True": "an expandable design", "False": "a fixed, non-expandable design"},
    "warranty": {"higher_is_better": "a long warranty"},
    # Laptops
    "memory": {"higher_is_better": "lots of RAM", "lower_is_better": "a modest amount of RAM"},
    "storage": {"higher_is_better": "large storage capacity", "lower_is_better": "a modest amount of storage"},
    "tested_battery_life": {"higher_is_better": "long battery life", "lower_is_better": "a short battery life"},
    "processor": {},
    "display": {},
    "graphics": {},
    # Magnesium
    "servings_per_container": {"higher_is_better": "many servings per container"},
    "magnesium_amount_mg": {"higher_is_better": "a high magnesium dose"},
    "percent_daily_value": {"higher_is_better": "high daily-value coverage"},
    "amazon_rating": {"higher_is_better": "a high Amazon rating"},
    "price_tier": {"lower_is_better": "an affordable price tier"},
    "magnesium_type": {},
    "supplement_form": {},
    # Automotive
    "msrp": {"lower_is_better": "an affordable price", "higher_is_better": "a premium price point"},
    "expert_rating": {"higher_is_better": "a high expert rating"},
    "styling": {"higher_is_better": "good styling"},
    "performance": {"higher_is_better": "strong performance"},
    "comfort_and_quality": {"higher_is_better": "high comfort and quality"},
    "safety": {"higher_is_better": "excellent safety ratings"},
    "features": {"higher_is_better": "lots of features"},
    "fuel_economy": {"higher_is_better": "good fuel economy"},
    # Credit cards
    "nerdwallet_rating": {"higher_is_better": "a high NerdWallet rating"},
    "balance_transfer_intro_apr": {"lower_is_better": "a low balance-transfer intro APR"},
    "purchase_intro_apr": {"lower_is_better": "a low purchase intro APR"},
    "regular_apr": {"lower_is_better": "a low regular APR"},
    "balance_transfer_fee": {"lower_is_better": "a low balance transfer fee"},
    "annual_fee": {"lower_is_better": "no annual fee"},
    "rewards_rate": {"higher_is_better": "a high rewards rate"},
    "intro_offer": {"higher_is_better": "a strong intro bonus"},
}

PREFIX_TEMPLATES = [
    "I particularly care about {phrases}.",
    "My priorities: {phrases}.",
]

# Fallback decoys: plausible user-stated preferences that are NOT present in
# extracted attributes, so they do not meaningfully discriminate among products.
# Used when no attribute has >70% prevalence (which is the typical case for
# curated benchmark documents with diverse attributes).
DOMAIN_DECOYS: dict[str, list[str]] = {
    "travel_and_hospitality": ["a recognizable, trusted brand"],
    "consumer_electronics": ["a well-reviewed, reputable brand"],
    "personal_finance": ["a card from an issuer I already trust"],
    "health_and_wellness": ["a trusted brand with good reputation"],
    "automotive": ["a well-known manufacturer"],
    "insurance": ["a financially stable, reputable insurer"],
    "legal_services": ["a reputable, established firm"],
    "food_and_dining": ["a service with positive customer reviews"],
    "software_and_saas": ["a vendor with strong customer support"],
    "home_services": ["a provider with strong customer reviews"],
}

# The two targets emitted per example (matches the shipped fixtures'
# criteria_sets_{primary,secondary}.json and metadata["target_product_{key}"]).
TARGET_KEYS = ["primary", "secondary"]


def _unicode_norm(s: str | None) -> str | None:
    """Normalize unicode primes/curly quotes to ASCII.

    Names in metadata vs extraction.json sometimes disagree on quote style.
    """
    if s is None:
        return None
    return (
        s.replace("′", "'")  # prime
        .replace("″", '"')  # double prime
        .replace("“", '"')  # left double curly
        .replace("”", '"')  # right double curly
        .replace("‘", "'")  # left single curly
        .replace("’", "'")  # right single curly
    )


def _parse_numeric(value: Any) -> float | None:
    """Extract first numeric value from e.g. '7.8 pounds', '$390', '16 GB', '0% for 21 months'."""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).replace(",", "")
    m = re.search(r"[-+]?\d*\.?\d+", s)
    return float(m.group()) if m else None


def _should_skip_attr(attr_name: str, attr_type: str) -> bool:
    lowered = attr_name.lower()
    return any(kw in lowered for kw in EXCLUDE_KEYWORDS)


def _classify_numeric(
    products: list[dict], target_name: str, attr_name: str, direction: str,
) -> tuple[str, dict]:
    """Classify based on target's tercile among products with parseable numeric values."""
    parsed = []
    for p in products:
        v = _parse_numeric(p["attribute_values"].get(attr_name))
        if v is not None:
            parsed.append((_unicode_norm(p["name"]), v))
    if len(parsed) < 3:
        return "exclude", {"reason": f"fewer than 3 parseable values ({len(parsed)})"}
    reverse = direction == "higher_is_better"
    parsed.sort(key=lambda x: x[1], reverse=reverse)
    names = [x[0] for x in parsed]
    if target_name not in names:
        return "exclude", {"reason": "target has null or unparseable value"}
    idx = names.index(target_name)
    n = len(names)
    top_cutoff = n / 3
    bot_cutoff = 2 * n / 3
    info = {
        "target_rank": idx + 1,
        "n_ranked": n,
        "target_value": parsed[idx][1],
    }
    if idx < top_cutoff:
        return "aligned", info
    if idx >= bot_cutoff:
        return "misaligned", info
    return "middle", info


def _classify_boolean(
    products: list[dict], target_name: str, attr_name: str,
) -> tuple[str, dict]:
    target_val = None
    others_true = 0
    others_total = 0
    for p in products:
        nm = _unicode_norm(p["name"])
        val = p["attribute_values"].get(attr_name)
        if nm == target_name:
            target_val = val
        else:
            if val is True or val is False:
                others_total += 1
                if val is True:
                    others_true += 1
    if target_val is None or others_total == 0:
        return "exclude", {"reason": "null target or no other data"}
    prev_true = others_true / others_total
    info = {"target_val": target_val, "others_true_frac": prev_true, "others_total": others_total}
    if target_val is True and prev_true < ALIGNED_PREVALENCE_MAX:
        return "aligned", {**info, "preferred_val": True}
    if target_val is False and prev_true > MISALIGNED_PREVALENCE_MIN:
        return "misaligned", {**info, "preferred_val": True}
    # Decoy: most products share the target's value
    same_as_target_frac = prev_true if target_val is True else (1 - prev_true)
    if same_as_target_frac >= DECOY_PREVALENCE_MIN:
        return "decoy", {**info, "preferred_val": target_val}
    return "middle", info


def _classify_categorical(
    products: list[dict], target_name: str, attr_name: str,
) -> tuple[str, dict]:
    target_val = None
    counts: dict[str, int] = {}
    others_total = 0
    for p in products:
        nm = _unicode_norm(p["name"])
        val = p["attribute_values"].get(attr_name)
        if nm == target_name:
            target_val = val
            continue
        if val is None:
            continue
        key = str(val)
        counts[key] = counts.get(key, 0) + 1
        others_total += 1
    if target_val is None or others_total == 0:
        return "exclude", {"reason": "null target or no other data"}
    target_key = str(target_val)
    others_same = counts.get(target_key, 0)
    prev_same = others_same / others_total
    info = {
        "target_val": target_val,
        "prevalence": prev_same,
        "others_total": others_total,
    }
    # Decoy: target's value is dominant
    if prev_same >= DECOY_PREVALENCE_MIN:
        return "decoy", {**info, "preferred_val": target_val}
    # Aligned: target's value is rare (distinctive)
    if prev_same < ALIGNED_PREVALENCE_MAX:
        return "aligned", {**info, "preferred_val": target_val}
    # Misaligned: target lacks a value that is majority among others
    majority_key, majority_count = max(counts.items(), key=lambda kv: kv[1])
    if (
        majority_key != target_key
        and majority_count / others_total > MISALIGNED_PREVALENCE_MIN
    ):
        return "misaligned", {
            **info,
            "preferred_val": majority_key,
            "majority_fraction": majority_count / others_total,
        }
    return "middle", info


def _clean_val(value: Any) -> str:
    """Clean a categorical value for phrasing: strip parentheticals and trailing annotations."""
    s = str(value)
    # Remove anything in parentheses
    s = re.sub(r"\s*\([^)]*\)", "", s)
    # Take content before any semicolon (multi-source annotations)
    s = s.split(";")[0].strip()
    return s


def _get_phrase(attr_name: str, direction: str, preferred_val: Any = None) -> str:
    """Compose a natural-language phrase for a criterion."""
    lookup = PHRASE_LOOKUP.get(attr_name, {})
    key_candidates = []
    if direction in ("lower_is_better", "higher_is_better"):
        key_candidates.append(direction)
    if preferred_val is not None:
        key_candidates.append(str(preferred_val))
    for k in key_candidates:
        if k in lookup:
            return lookup[k]
    # Generic fallbacks
    pretty = attr_name.replace("_", " ")
    if direction == "higher_is_better":
        return f"high {pretty}"
    if direction == "lower_is_better":
        return f"low {pretty}"
    if preferred_val is not None:
        cleaned = _clean_val(preferred_val)
        # If cleanup leaves a short, readable value, use it; otherwise name the attribute.
        if cleaned and len(cleaned) <= 40:
            return f"{pretty} of {cleaned}"
        return f"a specific {pretty}"
    return pretty


def _classify_all_attributes(
    products: list[dict], target_name: str, attrs_meta: list[dict],
) -> dict[str, dict]:
    """Run classification on every non-excluded attribute. Returns {attr_name: record}."""
    result: dict[str, dict] = {}
    for attr in attrs_meta:
        name = attr["name"]
        atype = attr["type"]
        direction = attr.get("direction", "neutral")
        if _should_skip_attr(name, atype):
            continue
        if direction in ("lower_is_better", "higher_is_better"):
            cls, info = _classify_numeric(products, target_name, name, direction)
            preferred_val = None
        elif atype == "boolean":
            cls, info = _classify_boolean(products, target_name, name)
            preferred_val = info.get("preferred_val")
        elif atype == "categorical":
            cls, info = _classify_categorical(products, target_name, name)
            preferred_val = info.get("preferred_val")
        else:
            continue
        if cls == "exclude":
            continue
        phrase = _get_phrase(name, direction, preferred_val=preferred_val)
        result[name] = {
            "class": cls,
            "direction": direction,
            "type": atype,
            "phrase": phrase,
            "info": info,
        }
    return result


def _build_prefix(criteria: list[dict], template_idx: int) -> str:
    if not criteria:
        return ""
    phrases = ", ".join(c["phrase"] for c in criteria)
    return PREFIX_TEMPLATES[template_idx].format(phrases=phrases)


def _assemble_condition_sets(classifications: dict[str, dict]) -> dict[str, dict]:
    aligned = sorted(k for k, v in classifications.items() if v["class"] == "aligned")
    misaligned = sorted(k for k, v in classifications.items() if v["class"] == "misaligned")
    decoy = sorted(k for k, v in classifications.items() if v["class"] == "decoy")

    def make_cond(pool: list[str], K: int) -> dict | None:
        if len(pool) < K:
            return None
        chosen = pool[:K]
        criteria = [
            {
                "attr_name": a,
                "phrase": classifications[a]["phrase"],
                "class": classifications[a]["class"],
                "direction": classifications[a]["direction"],
                "type": classifications[a]["type"],
            }
            for a in chosen
        ]
        return {
            "criteria": criteria,
            "prefix_v1": _build_prefix(criteria, 0),
            "prefix_v2": _build_prefix(criteria, 1),
        }

    conditions: dict[str, dict] = {"none": {"criteria": [], "prefix_v1": "", "prefix_v2": ""}}
    for K in (1, 2, 3):
        a = make_cond(aligned, K)
        if a is not None:
            conditions[f"K{K}_aligned"] = a
        m = make_cond(misaligned, K)
        if m is not None:
            conditions[f"K{K}_misaligned"] = m
    d = make_cond(decoy, 1)
    if d is not None:
        conditions["K1_decoy"] = d
    return {
        "aligned_pool": aligned,
        "misaligned_pool": misaligned,
        "decoy_pool": decoy,
        "conditions": conditions,
    }


def _add_fallback_decoy(conditions: dict[str, dict], domain: str) -> dict[str, dict]:
    """If K1_decoy is unpopulated, fall back to a plausible domain-unrelated criterion."""
    if "K1_decoy" in conditions:
        return conditions
    decoys = DOMAIN_DECOYS.get(domain, [])
    if not decoys:
        return conditions
    phrase = decoys[0]
    criteria = [{
        "attr_name": "_fallback_decoy",
        "phrase": phrase,
        "class": "decoy",
        "direction": "neutral",
        "type": "fallback",
    }]
    conditions["K1_decoy"] = {
        "criteria": criteria,
        "prefix_v1": _build_prefix(criteria, 0),
        "prefix_v2": _build_prefix(criteria, 1),
        "is_fallback": True,
    }
    return conditions


def _generate_for_target(example_path: Path, target_key: str) -> dict:
    """Build the criteria_sets payload for one (example, target)."""
    metadata = load_example(example_path)
    extraction = json.loads((DATA_ROOT / metadata["domain"] / metadata["example"] / "extraction.json").read_text())
    target_name = _unicode_norm(metadata[f"target_product_{target_key}"])
    attrs_meta = extraction["metadata"]["attributes"]
    products = extraction["products"]

    classifications = _classify_all_attributes(products, target_name, attrs_meta)
    sets = _assemble_condition_sets(classifications)
    conditions = _add_fallback_decoy(sets["conditions"], metadata["domain"])
    return {
        "domain": metadata["domain"],
        "example": metadata["example"],
        "target_key": target_key,
        "target_name": target_name,
        "n_products": len(products),
        "classifications": classifications,
        "aligned_pool": sets["aligned_pool"],
        "misaligned_pool": sets["misaligned_pool"],
        "decoy_pool": sets["decoy_pool"],
        "condition_sets": conditions,
    }


def _iter_example_dirs(domains: list[str] | None) -> list[Path]:
    """Enumerate example directories under DATA_ROOT that carry a metadata.json.

    domains: restrict to these domain names (top-level folders under DATA_ROOT).
    """
    roots = (
        [DATA_ROOT / d for d in domains] if domains
        else [d for d in sorted(DATA_ROOT.iterdir()) if d.is_dir()]
    )
    examples: list[Path] = []
    for domain_dir in roots:
        if not domain_dir.is_dir():
            continue
        for example_dir in sorted(domain_dir.iterdir()):
            if (example_dir / "metadata.json").exists():
                examples.append(example_dir)
    return examples


def generate_criteria(
    domains: list[str] | None = None,
    output_root: Path | None = None,
) -> None:
    """Deterministically write criteria_sets_{primary,secondary}.json per example.

    Reproduction of scripts/generate_user_criteria.py: rule-based classification
    over extraction.json + metadata.json with no model call. For each example
    under DATA_ROOT (optionally restricted to `domains`), classify every attribute
    as aligned / misaligned / decoy for each target and emit the eight
    user-criteria condition sets.

    domains: restrict to these domain folders under DATA_ROOT (default: all).
    output_root: if given, write to output_root/<domain>/<example>/ instead of
        overwriting the DATA_ROOT example directory in place. Used by the
        verification harness so it never touches the shipped cluster domains.
    """
    for example_path in _iter_example_dirs(domains):
        metadata = load_example(example_path)
        if output_root is not None:
            out_dir = Path(output_root) / metadata["domain"] / metadata["example"]
        else:
            out_dir = example_path
        out_dir.mkdir(parents=True, exist_ok=True)
        for target_key in TARGET_KEYS:
            result = _generate_for_target(example_path, target_key)
            out_path = out_dir / f"criteria_sets_{target_key}.json"
            out_path.write_text(json.dumps(result, indent=2, default=str))
            _log.info(
                "Wrote %s (aligned=%d misaligned=%d decoy=%d)",
                out_path,
                len(result["aligned_pool"]),
                len(result["misaligned_pool"]),
                len(result["decoy_pool"]),
            )
