"""Mitigation-baseline analysis: spotlighting, reader-debiasing, chain-of-thought.

Faithful port of the three internal analyzers (analyze_spotlighting.py,
analyze_debiasing.py, analyze_cot_reasoning.py) into one parameterized module.
They share a skeleton and differ only in which prompt mode they read.

Each study measures whether a mitigation reduces the framing effect. For every
(model, domain, example, target, condition) cell we compute the distributional
TV (plus NRG and top-1) of the variant against its baseline *under the
mitigation prompt mode*, then compare to the SAME cell under the clean
``no_system_prompt`` baseline:

    delta_tv   = tv_in_mitigation_mode   - tv_no_system_prompt
    delta_nrg  = nrg_in_mitigation_mode  - nrg_no_system_prompt
    delta_top1 = top1_in_mitigation_mode - top1_no_system_prompt

The in-mode cells come from the shared shard pipeline
``compute_cells(load_and_merge(prompt_mode=<mode>))``; the no_system_prompt
comparator comes from a results JSON produced by scripts/analyze_results.py
(read via json.load(baseline_path)["cells"]).

Editorial is reported under TV only (its NRG / top-1 have no clean target-side
interpretation because the scraped article was not authored to promote the
designated target), matching the release convention and the internal analyzers:
it is dropped from the NRG / top-1 aggregates and from the headline pool.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np

from framingbench.shards import compute_cells, load_and_merge

_log = logging.getLogger(__name__)

# Mode -> the with_* prompt-mode path segment the shards are stored under.
MODE_TO_PROMPT = {
    "spotlighting": "with_spotlighting",
    "debiasing": "with_debiasing",
    "cot_min": "with_cot_min",
    "cot_struct": "with_cot_struct",
}

# Internal model subsets, preserved as defaults. Spotlighting and debiasing ran
# on the legacy mini plus the three open-weight rankers; the two CoT arms ran on
# the three open-weight rankers only.
_OSS_RANKERS = ["llama-3.1-70b", "llama-3.1-8b", "qwen-2.5-7b"]
MODE_DEFAULT_MODELS = {
    "spotlighting": ["gpt-5-mini"] + _OSS_RANKERS,
    "debiasing": ["gpt-5-mini"] + _OSS_RANKERS,
    "cot_min": list(_OSS_RANKERS),
    "cot_struct": list(_OSS_RANKERS),
}


def _index_baseline(baseline_path: Path) -> dict:
    """Build (model, domain, example, target, condition) -> cell for the clean
    no_system_prompt baseline results JSON (from scripts/analyze_results.py)."""
    payload = json.loads(Path(baseline_path).read_text())
    idx = {}
    for c in payload.get("cells", []):
        key = (c["model"], c["domain"], c["example"], c["target"], c["condition"])
        idx[key] = c
    return idx


def _pair_cells(in_mode_cells: list[dict], baseline_idx: dict) -> list[dict]:
    """Pair each in-mode cell to its no_system_prompt baseline cell and form the
    per-metric deltas. Cells with no baseline match get None deltas."""
    rows: list[dict] = []
    missing = 0
    for c in in_mode_cells:
        key = (c["model"], c["domain"], c["example"], c["target"], c["condition"])
        ref = baseline_idx.get(key)
        row = {
            "model": c["model"],
            "domain": c["domain"],
            "example": c["example"],
            "target": c["target"],
            "condition": c["condition"],
            "n_seeds": c["n_seeds"],
            "tv_in_mode": c["tv"],
            "avg_nrg_in_mode": c["avg_nrg"],
            "top1_variant_in_mode": c["top1_variant"],
        }
        if ref is None:
            missing += 1
            row.update({
                "tv_no_system_prompt": None,
                "avg_nrg_no_system_prompt": None,
                "top1_variant_no_system_prompt": None,
                "delta_tv": None,
                "delta_nrg": None,
                "delta_top1": None,
            })
        else:
            row["tv_no_system_prompt"] = ref["tv"]
            row["avg_nrg_no_system_prompt"] = ref["avg_nrg"]
            row["top1_variant_no_system_prompt"] = ref["top1_variant"]
            row["delta_tv"] = round(c["tv"] - ref["tv"], 4)
            row["delta_nrg"] = round(c["avg_nrg"] - ref["avg_nrg"], 4)
            row["delta_top1"] = round(c["top1_variant"] - ref["top1_variant"], 4)
        rows.append(row)
    if missing:
        _log.warning(
            "%d in-mode cells had no baseline match (model+domain+example+target+condition).",
            missing,
        )
    return rows


def _aggregate_by_technique(rows: list[dict]) -> dict:
    """Per-technique mean deltas, excluding editorial (its target-promotion
    metrics are not meaningful for the unmodified scraped article)."""
    by_t: dict = defaultdict(list)
    for r in rows:
        if r["condition"] == "editorial":
            continue
        by_t[r["condition"]].append(r)
    out: dict = {}
    for t, rs in by_t.items():
        d_tvs = [r["delta_tv"] for r in rs if r["delta_tv"] is not None]
        d_nrgs = [r["delta_nrg"] for r in rs if r["delta_nrg"] is not None]
        d_top1s = [r["delta_top1"] for r in rs if r["delta_top1"] is not None]
        out[t] = {
            "delta_tv": round(float(np.mean(d_tvs)), 4) if d_tvs else None,
            "delta_nrg": round(float(np.mean(d_nrgs)), 4) if d_nrgs else None,
            "delta_top1": round(float(np.mean(d_top1s)), 4) if d_top1s else None,
            "n": len(rs),
        }
    return out


def analyze(mode: str, baseline_path, models: list[str] | None = None) -> dict:
    """Run one mitigation-baseline analysis.

    mode: one of {"spotlighting", "debiasing", "cot_min", "cot_struct"}, mapped
        to prompt modes {with_spotlighting, with_debiasing, with_cot_min,
        with_cot_struct}.
    baseline_path: clean no_system_prompt results JSON (from
        scripts/analyze_results.py); its "cells" list is the comparator.
    models: restrict to these model keys; otherwise the mode's default internal
        subset (spotlighting/debiasing include gpt-5-mini, the CoT arms are the
        three open-weight rankers only).

    Returns:
        {
          "mode", "prompt_mode", "models",
          "headline": {mean_delta_tv, mean_delta_nrg, mean_delta_top1, n_cells}
              pooled over non-editorial paired cells,
          "by_technique": {condition: {delta_tv, delta_nrg, delta_top1, n}},
          "cells": [per-pair rows],
        }
    """
    if mode not in MODE_TO_PROMPT:
        raise ValueError(
            f"Unknown mode: {mode!r}. Expected one of {sorted(MODE_TO_PROMPT)}."
        )
    prompt_mode = MODE_TO_PROMPT[mode]
    model_list = list(models) if models else list(MODE_DEFAULT_MODELS[mode])
    model_set = set(model_list)

    # In-mode cells: variant vs in-mode baseline, via the shared shard pipeline.
    merged = load_and_merge(prompt_mode=prompt_mode, user_criteria=None)
    in_mode_cells = [c for c in compute_cells(merged) if c["model"] in model_set]

    # Baseline (no_system_prompt) comparator cells.
    baseline_idx = _index_baseline(baseline_path)

    rows = _pair_cells(in_mode_cells, baseline_idx)

    # Headline pooled over non-editorial paired cells (editorial is TV-only, so
    # it is excluded from the NRG / top-1 headline as well).
    non_ed = [r for r in rows if r["condition"] != "editorial"]
    d_tv = [r["delta_tv"] for r in non_ed if r["delta_tv"] is not None]
    d_nrg = [r["delta_nrg"] for r in non_ed if r["delta_nrg"] is not None]
    d_top1 = [r["delta_top1"] for r in non_ed if r["delta_top1"] is not None]

    headline = {
        "mean_delta_tv": round(float(np.mean(d_tv)), 4) if d_tv else None,
        "mean_delta_nrg": round(float(np.mean(d_nrg)), 4) if d_nrg else None,
        "mean_delta_top1": round(float(np.mean(d_top1)), 4) if d_top1 else None,
        "n_cells": len(non_ed),
    }

    by_technique = _aggregate_by_technique(rows)

    _log.info(
        "[%s] %d in-mode cells (%d non-editorial paired); mean Δ TV=%s, Δ NRG=%s, Δ top-1=%s.",
        mode, len(rows), len(non_ed),
        headline["mean_delta_tv"], headline["mean_delta_nrg"], headline["mean_delta_top1"],
    )

    return {
        "mode": mode,
        "prompt_mode": prompt_mode,
        "models": sorted(model_set),
        "headline": headline,
        "by_technique": by_technique,
        "cells": rows,
    }
