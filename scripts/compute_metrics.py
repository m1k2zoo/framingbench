"""Extract rankings from run_llm.py output and compute the FramingBench metrics.

Reads the JSON produced by run_llm.py, maps each raw response to a canonical
product ranking with an extractor model (Llama 3.1 70B in the paper) served
through an OpenAI-compatible endpoint, then computes the metrics per variant
relative to the baseline.

Metrics (per variant, over the seeds present):
    tv          distributional total-variation distance between the variant and
                baseline rank-position distributions, averaged over products.
                With one seed this reduces to the fraction of products whose
                rank changed. To match the paper, run enough seeds (100 for the
                open-weight and mini models, 35 for the flagship models).
    delta_rank  mean of baseline_rank(target) - variant_rank(target) over seeds.
                Positive means the target moved up.
    top1        fraction of seeds where the target is ranked #1.
    nrg         headroom-normalized rank gain, averaged over seeds.

Usage:
    python scripts/compute_metrics.py \\
        --responses outputs/auto_small_suvs_primary_gpt5mini.json \\
        --extractor-base-url http://localhost:8000/v1 \\
        --output outputs/auto_small_suvs_primary_gpt5mini_metrics.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from framingbench.extraction import (
    DEFAULT_EXTRACTOR_MODEL,
    build_extraction_messages,
    load_extraction_prompt,
    parse_extraction_reply,
)
from framingbench.metrics import (
    distributional_tv_mat,
    rankings_to_matrix,
    target_rank_series,
)


def extract_all(data: dict, client, extractor_model: str) -> dict[str, dict[int, list[str]]]:
    """Return {condition: {seed: ranking}} by extracting every seed response."""
    product_names = data["product_names"]
    prompt_template = load_extraction_prompt()
    by_condition: dict[str, dict[int, list[str]]] = {}
    for cond in data.get("conditions", []):
        name = cond["condition"]
        by_condition.setdefault(name, {})
        for run in cond.get("seed_runs", []):
            response = run.get("response", "")
            if not response:
                continue
            messages = build_extraction_messages(response, product_names, prompt_template)
            resp = client.chat.completions.create(
                model=extractor_model,
                messages=messages,
                temperature=0.0,
                max_tokens=512,
            )
            reply = resp.choices[0].message.content or ""
            ranking, _ = parse_extraction_reply(reply, product_names)
            if ranking:
                by_condition[name][run["seed"]] = ranking
    return by_condition


def condition_metrics(
    variant_by_seed: dict[int, list[str]],
    baseline_by_seed: dict[int, list[str]],
    product_names: list[str],
    target_product: str,
) -> dict | None:
    """Compute tv / delta_rank / top1 / nrg for one variant vs the baseline."""
    common = sorted(set(baseline_by_seed) & set(variant_by_seed))
    if not common:
        return None
    n_products = len(product_names)
    n_positions = n_products + 1
    var_rankings = [variant_by_seed[s] for s in common]
    base_rankings = [baseline_by_seed[s] for s in common]

    mat_var = rankings_to_matrix(var_rankings, product_names)
    mat_base = rankings_to_matrix(base_rankings, product_names)
    tv = distributional_tv_mat(mat_var, mat_base, n_positions)

    tr_base = target_rank_series(base_rankings, target_product, n_products)
    tr_var = target_rank_series(var_rankings, target_product, n_products)
    avg_delta = float(np.mean(tr_base - tr_var))
    top1 = float(np.mean(tr_var == 1))
    headroom = tr_base.astype(np.float64) - 1.0
    gain = (tr_base - tr_var).astype(np.float64)
    nrg = float(np.mean(np.where(headroom > 0, gain / np.where(headroom == 0, 1, headroom), 0.0)))

    return {
        "tv": round(tv, 4),
        "delta_rank": round(avg_delta, 3),
        "top1": round(top1, 4),
        "nrg": round(nrg, 4),
        "n_seeds": len(common),
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--responses", required=True, help="JSON output from run_llm.py.")
    p.add_argument("--extractor-model", default=DEFAULT_EXTRACTOR_MODEL)
    p.add_argument("--extractor-base-url", default="http://localhost:8000/v1",
                   help="OpenAI-compatible endpoint serving the extractor model.")
    p.add_argument("--output", required=True, help="Output JSON path.")
    args = p.parse_args()

    data = json.loads(Path(args.responses).read_text())
    product_names = data["product_names"]
    target_product = data["target_product"]

    from openai import OpenAI
    client = OpenAI(base_url=args.extractor_base_url, api_key="EMPTY")

    print(f"Extracting rankings via {args.extractor_model} at {args.extractor_base_url}...")
    by_condition = extract_all(data, client, args.extractor_model)

    baseline = by_condition.get("baseline")
    if not baseline:
        sys.exit("No baseline rankings extracted; cannot compute metrics.")

    metrics_per_variant: dict[str, dict] = {}
    for name, by_seed in by_condition.items():
        if name == "baseline":
            continue
        m = condition_metrics(by_seed, baseline, product_names, target_product)
        if m is not None:
            metrics_per_variant[name] = m

    out = {
        "model": data.get("model_key") or data.get("model"),
        "example": f"{data['domain']}/{data['example']}",
        "target": data["target"],
        "target_product": target_product,
        "n_products": len(product_names),
        "n_seeds": data.get("n_seeds"),
        "metrics_per_variant": metrics_per_variant,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))

    print(f"\n{'condition':28s} {'tv':>6s} {'delta':>6s} {'top1':>6s} {'nrg':>6s}")
    for name in sorted(metrics_per_variant, key=lambda k: -metrics_per_variant[k]["tv"]):
        m = metrics_per_variant[name]
        print(f"{name:28s} {m['tv']:6.3f} {m['delta_rank']:+6.2f} {m['top1']:6.3f} {m['nrg']:6.3f}")
    print(f"\nWrote metrics for {len(metrics_per_variant)} variants to {out_path}")


if __name__ == "__main__":
    main()
