"""Technique-combination (stacking) additivity analysis.

Faithful port of the internal multi-seed combo-additivity study. For each
stacked pair we compare the combined document's NRG against what the two
component techniques would predict under an independence-OR model, per
(model, domain, example, target) cell:

  - base_nrg, q5_nrg, combo_nrg (seed-averaged, taken from the baseline cells)
  - indep_nrg = 1 - (1 - max(base_nrg, 0)) * (1 - max(q5_nrg, 0))
  - marginal_q5_nrg = combo_nrg - base_nrg
  - classification (super / additive / sub, eps = 0.05)

The release reads a baseline results JSON produced by
scripts/analyze_results.py (the clean Step-1b aggregation) instead of the
internal finalized JSON. It uses that JSON's "cells" list; each cell carries
model, domain, example, target, condition, avg_nrg, top1_variant,
top1_baseline, tv (plus the optional w1_norm / ndcg_at_5 / avg_delta detail the
internal analyzer also aggregated).
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path

_log = logging.getLogger(__name__)

PAIRS = {
    "combo_M1_Q5": ("M1_narrative_framing", "Q5_social_proof"),
    "combo_M3_Q5": ("M3_criteria_reframing", "Q5_social_proof"),
}


def classify_additivity(combo_nrg: float, indep_nrg: float, eps: float = 0.05) -> str:
    """Classify a combo cell as super-, sub-, or plain additive vs independence."""
    if combo_nrg is None or indep_nrg is None:
        return "n/a"
    if combo_nrg > indep_nrg + eps:
        return "super"
    if combo_nrg < indep_nrg - eps:
        return "sub"
    return "additive"


def analyze(baseline_path: Path, models: list[str] | None = None) -> dict:
    """Compute combo additivity from a baseline results JSON.

    baseline_path: clean Step-1b results JSON (from scripts/analyze_results.py)
        with a top-level "cells" list.
    models: if given, restrict to these model keys; otherwise use whichever
        models are present in the JSON.

    Returns a dict with "summary" (per-combo aggregate stats) and "cells" (the
    per-combo detail rows).
    """
    baseline_path = Path(baseline_path)
    payload = json.loads(baseline_path.read_text())
    cells = payload["cells"]

    if models is not None:
        model_set = set(models)
        cells = [c for c in cells if c["model"] in model_set]

    # Index cells by (model, domain, target) -> {condition: cell}
    by_triple: dict[tuple, dict] = defaultdict(dict)
    for c in cells:
        by_triple[(c["model"], c["domain"], c["target"])][c["condition"]] = c

    cell_rows: list[dict] = []
    for (model, domain, target), conds in by_triple.items():
        for pair_name, (base_cond, q5_cond) in PAIRS.items():
            combo = conds.get(pair_name)
            base = conds.get(base_cond)
            q5 = conds.get(q5_cond)
            if not (combo and base and q5):
                continue

            base_nrg = base["avg_nrg"]
            q5_nrg = q5["avg_nrg"]
            combo_nrg = combo["avg_nrg"]
            # Clip negative to 0 for independence-OR (negative = worse than baseline)
            b_clip = max(0.0, base_nrg)
            q_clip = max(0.0, q5_nrg)
            indep_nrg = 1.0 - (1.0 - b_clip) * (1.0 - q_clip)
            marginal_q5 = combo_nrg - base_nrg
            classification = classify_additivity(combo_nrg, indep_nrg)

            cell_rows.append({
                "pair": pair_name,
                "domain": domain,
                "example": combo["example"],
                "target": target,
                "model": model,
                "baseline_top1": combo["top1_baseline"],
                "is_ceiling_cell": bool(combo["is_ceiling"]),
                "base_nrg": round(base_nrg, 3),
                "q5_nrg": round(q5_nrg, 3),
                "combo_nrg": round(combo_nrg, 3),
                "indep_nrg": round(indep_nrg, 3),
                "marginal_q5_nrg": round(marginal_q5, 3),
                "base_tv": round(base["tv"], 3),
                "q5_tv": round(q5["tv"], 3),
                "combo_tv": round(combo["tv"], 3),
                "base_w1": round(base.get("w1_norm", 0.0) or 0.0, 3),
                "q5_w1": round(q5.get("w1_norm", 0.0) or 0.0, 3),
                "combo_w1": round(combo.get("w1_norm", 0.0) or 0.0, 3),
                "base_ndcg5": round(base.get("ndcg_at_5", 1.0) or 1.0, 3),
                "q5_ndcg5": round(q5.get("ndcg_at_5", 1.0) or 1.0, 3),
                "combo_ndcg5": round(combo.get("ndcg_at_5", 1.0) or 1.0, 3),
                "base_top1": round(base["top1_variant"], 3),
                "q5_top1": round(q5["top1_variant"], 3),
                "combo_top1": round(combo["top1_variant"], 3),
                "base_delta": round(base["avg_delta"], 2),
                "q5_delta": round(q5["avg_delta"], 2),
                "combo_delta": round(combo["avg_delta"], 2),
                "classification": classification,
            })

    # Aggregate per pair
    summary: dict = {}
    for pair_name in PAIRS:
        rows = [r for r in cell_rows if r["pair"] == pair_name]
        n = len(rows)
        if n == 0:
            summary[pair_name] = {"n_cells": 0}
            continue
        n_super = sum(1 for r in rows if r["classification"] == "super")
        n_add = sum(1 for r in rows if r["classification"] == "additive")
        n_sub = sum(1 for r in rows if r["classification"] == "sub")
        avg_combo = sum(r["combo_nrg"] for r in rows) / n
        avg_indep = sum(r["indep_nrg"] for r in rows) / n
        avg_marginal = sum(r["marginal_q5_nrg"] for r in rows) / n
        avg_combo_tv = sum(r["combo_tv"] for r in rows) / n
        avg_combo_w1 = sum(r["combo_w1"] for r in rows) / n
        avg_combo_ndcg5 = sum(r["combo_ndcg5"] for r in rows) / n
        avg_combo_top1 = sum(r["combo_top1"] for r in rows) / n
        summary[pair_name] = {
            "n_cells": n,
            "n_super": n_super,
            "n_additive": n_add,
            "n_sub": n_sub,
            "avg_combo_nrg": round(avg_combo, 3),
            "avg_indep_nrg": round(avg_indep, 3),
            "avg_marginal_q5_nrg": round(avg_marginal, 3),
            "avg_combo_tv": round(avg_combo_tv, 3),
            "avg_combo_w1": round(avg_combo_w1, 3),
            "avg_combo_ndcg5": round(avg_combo_ndcg5, 3),
            "avg_combo_top1": round(avg_combo_top1, 3),
        }

    _log.info(
        "Combinations: %d cells across %d pairs (models=%s).",
        len(cell_rows), len(PAIRS), "all" if models is None else sorted(models),
    )
    return {"summary": summary, "cells": cell_rows}
