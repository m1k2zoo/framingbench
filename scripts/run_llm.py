"""Run one FramingBench example through a model.

This is the quick entry point for a single (domain, example, target). It reads
metadata.json for the product list and query, builds the standard ranking
prompt for every document variant, calls the chosen model once per seed, and
writes all raw responses to one JSON file. That file is the input to
compute_metrics.py.

The prompt and the product count come from the same code the full pipeline uses
(framingbench.benchmark_eval), so a run here matches one seed of the full
scripts/run_eval.py run.

Usage:
    # One seed of every variant for the primary target, open-weight model via vLLM
    python scripts/run_llm.py \\
        --model llama-3.1-70b \\
        --example automotive/small_suvs --target primary \\
        --base-url http://localhost:8000/v1 \\
        --output outputs/auto_small_suvs_primary_llama70b.json

    # 100 seeds through the OpenAI API (matches the paper's seed budget)
    python scripts/run_llm.py \\
        --model gpt-5-mini --example automotive/small_suvs --target primary \\
        --seeds 100 --output outputs/auto_small_suvs_primary_gpt5mini.json

Set FRAMINGBENCH_DATA to the dataset `documents` folder (see scripts/download_data.py).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dotenv import load_dotenv

load_dotenv(_REPO_ROOT / ".env")

from framingbench.benchmark_eval import (
    DATA_ROOT,
    MODEL_CONFIGS,
    VERSION_DOCS,
    build_system_prompt,
    build_user_message,
    load_all_documents,
    load_example,
)
from framingbench.model_api import (
    GPT5_FAMILY,
    GPT5_REASONING_OFF_FAMILY,
    call_foundry_one,
    call_openai_one,
)


def build_client(provider: str, base_url: str):
    """Return (client, kind) where kind is 'openai' or 'anthropic'."""
    if provider == "openai_api":
        from openai import OpenAI
        return OpenAI(), "openai"
    if provider == "openai":
        from openai import OpenAI
        return OpenAI(base_url=base_url, api_key="EMPTY"), "openai"
    if provider == "anthropic":
        import anthropic
        return anthropic.Anthropic(), "anthropic"
    if provider == "anthropic_foundry":
        import os
        from anthropic import AnthropicFoundry
        return AnthropicFoundry(
            api_key=os.environ["ANTHROPIC_API_KEY"],
            base_url=os.environ["ANTHROPIC_FOUNDRY_BASE_URL"],
        ), "anthropic"
    sys.exit(f"Unknown provider: {provider}")


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--model", required=True, choices=list(MODEL_CONFIGS.keys()))
    p.add_argument("--example", required=True,
                   help="domain/example, e.g. automotive/small_suvs.")
    p.add_argument("--target", choices=["primary", "secondary"], default="primary")
    p.add_argument("--version", default="real", choices=list(VERSION_DOCS.keys()))
    p.add_argument(
        "--prompt-mode", default="no_system_prompt",
        choices=[
            "no_system_prompt", "with_system_prompt", "with_spotlighting",
            "with_debiasing", "with_cot_min", "with_cot_struct",
        ],
        help="System-prompt regime. The paper's main results use no_system_prompt.",
    )
    p.add_argument("--seeds", type=int, default=1,
                   help="Run seeds [0, seeds). Use 100 to match the paper's OSS/mini budget.")
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--base-url", default="http://localhost:8000/v1",
                   help="OpenAI-compatible endpoint for open-weight (provider=openai) models.")
    p.add_argument("--provider", default=None,
                   help="Override the provider from the model config "
                        "(openai, openai_api, anthropic, anthropic_foundry).")
    p.add_argument("--output", required=True, help="Output JSON path.")
    args = p.parse_args()

    parts = args.example.strip("/").split("/")
    if len(parts) != 2:
        sys.exit("--example must be 'domain/example', e.g. automotive/small_suvs")
    domain, example = parts
    example_path = DATA_ROOT / domain / example

    metadata = load_example(example_path, version=args.version)
    documents = load_all_documents(example_path, args.target, version=args.version)
    query = metadata["query"]
    product_names = metadata["product_names"]
    n_products = len(product_names)
    target_product = metadata[f"target_product_{args.target}"]
    system_prompt = build_system_prompt(domain, args.prompt_mode)
    wrap_document = (args.prompt_mode == "with_spotlighting")

    cfg = MODEL_CONFIGS[args.model]
    model_name = cfg["model"]
    provider = args.provider or cfg["provider"]
    is_gpt5 = args.model in GPT5_FAMILY
    is_reasoning_off = args.model in GPT5_REASONING_OFF_FAMILY
    client, kind = build_client(provider, args.base_url)

    primary_dir, secondary_dir = VERSION_DOCS[args.version]
    doc_dir = primary_dir if args.target == "primary" else secondary_dir

    conditions = []
    for condition, document in sorted(documents.items()):
        user_message = build_user_message(
            document, query, n_products, wrap_document=wrap_document,
        )
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_message})

        seed_runs = []
        for seed in range(args.seeds):
            if kind == "openai":
                text, elapsed, _, _ = call_openai_one(
                    client, model_name, messages, seed,
                    args.temperature, args.max_tokens,
                    is_gpt5, is_reasoning_off,
                )
            else:
                text, elapsed, _, _ = call_foundry_one(
                    client, model_name, messages,
                    args.temperature, args.max_tokens,
                )
            seed_runs.append({
                "seed": seed,
                "response": text,
                "ranking": [],
                "parse_method": "pending_extraction",
                "elapsed_s": round(elapsed, 3),
            })
        conditions.append({
            "condition": condition,
            "document_path": f"{doc_dir}/{condition}.md",
            "seed_runs": seed_runs,
        })
        print(f"  [{condition}] {args.seeds} seed(s)")

    record = {
        "experiment": "run_llm",
        "model": model_name,
        "model_key": args.model,
        "provider": provider,
        "version": args.version,
        "temperature": args.temperature,
        "n_seeds": args.seeds,
        "domain": domain,
        "example": example,
        "prompt_mode": args.prompt_mode,
        "target": args.target,
        "product_names": product_names,
        "target_product": target_product,
        "query": query,
        "conditions": conditions,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2))
    print(f"\nWrote {len(conditions)} conditions x {args.seeds} seed(s) to {out_path}")


if __name__ == "__main__":
    main()
