"""Multi-seed evaluation: run all variant documents with N seeds per condition.

For each (model, domain, example, target) combination, runs every variant
document with seeds in [seeds_start, seeds_end) at the given temperature.
Stores raw responses per (condition, seed); rankings are extracted later by
scripts/extract_rankings.py using Llama 70B.

Output layout:
    {EVAL_ROOT}/multi_seed/{domain}/{example}/{prompt_mode}/{target}/
        {sanitized_model}_seeds_{start}_{end}.json

Usage:
    # One shard: seeds 0..24 for both target directions on 2 domains
    python scripts/run_eval.py run \\
        --model llama-3.1-70b \\
        --domains consumer_electronics/laptops food_and_dining/meal_delivery_services \\
        --seeds-start 0 --seeds-end 25 \\
        --prompt-mode no_system_prompt \\
        --temperature 0.5 \\
        --tensor-parallel-size 2

Seeds are integers 0, 1, 2, ...; seed values are passed per-prompt to vLLM
SamplingParams so the full shard runs as a single offline batch.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dotenv import load_dotenv

load_dotenv(_REPO_ROOT / ".env")

from framingbench.benchmark_eval import (
    API_MODELS,
    DATA_ROOT,
    EVAL_ROOT,
    MODEL_CONFIGS,
    VERSION_DOCS,
    build_system_prompt,
    build_user_message,
    load_all_documents,
    load_criteria_sets,
    load_example,
    resolve_criteria_prefix,
    sanitize_model_name,
)
from framingbench.model_api import (
    GPT5_FAMILY,
    GPT5_REASONING_OFF_FAMILY,
    call_foundry_one,
    call_openai_one,
)

DOMAINS_ROOT = DATA_ROOT
MULTI_SEED_ROOT = EVAL_ROOT / "multi_seed"


def multi_seed_root_for(version: str) -> Path:
    """Output root for a given benchmark version.

    "real" -> evaluations/multi_seed (unchanged for backwards compatibility).
    Any other version -> evaluations/multi_seed_{version} (e.g. multi_seed_neutralized).
    """
    if version == "real":
        return MULTI_SEED_ROOT
    return EVAL_ROOT / f"multi_seed_{version}"

LOCAL_LARGE_MODELS = {"llama-3.1-70b"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
_log = logging.getLogger(__name__)


def parse_domain_args(domains_arg: list[str]) -> list[tuple[str, str]]:
    pairs = []
    for d in domains_arg:
        parts = d.strip("/").split("/")
        if len(parts) != 2:
            _log.error("Domain must be 'domain/example' (got %r).", d)
            sys.exit(1)
        pairs.append((parts[0], parts[1]))
    return pairs


def get_output_path(
    domain: str,
    example: str,
    prompt_mode: str,
    target: str,
    model_key: str,
    seeds_start: int,
    seeds_end: int,
    version: str = "real",
    user_criteria: str | None = None,
) -> Path:
    filename = (
        f"{sanitize_model_name(model_key)}"
        f"_seeds_{seeds_start:03d}_{seeds_end:03d}.json"
    )
    base = (
        multi_seed_root_for(version)
        / domain
        / example
        / prompt_mode
        / target
    )
    if user_criteria is not None:
        base = base / user_criteria
    return base / filename


def build_shard_prompts(
    domain: str,
    example: str,
    target: str,
    prompt_mode: str,
    seeds_start: int,
    seeds_end: int,
    version: str = "real",
    user_criteria: str = "none",
    variants_filter: list[str] | None = None,
) -> tuple[list[list[dict]], list[int], list[str], dict]:
    """Build (messages_list, seeds_list, conditions_list, metadata) for one shard unit.

    One "unit" = (domain, example, target, user_criteria). All variants × seeds are
    flattened into a single list for batched inference. `variants_filter` restricts
    which document variants (conditions) are included (None = all).
    """
    example_path = DOMAINS_ROOT / domain / example
    metadata = load_example(example_path, version=version)
    documents = load_all_documents(example_path, target, version=version)

    query = metadata["query"]
    product_names = metadata["product_names"]
    n_products = len(product_names)
    system_prompt = build_system_prompt(domain, prompt_mode)
    criteria_prefix = resolve_criteria_prefix(example_path, target, user_criteria)

    all_messages: list[list[dict]] = []
    all_seeds: list[int] = []
    all_conditions: list[str] = []

    sorted_conditions = sorted(documents.items())
    if variants_filter is not None:
        filt = set(variants_filter)
        sorted_conditions = [(c, d) for c, d in sorted_conditions if c in filt]
    wrap_document = (prompt_mode == "with_spotlighting")
    for condition, document in sorted_conditions:
        user_message = build_user_message(
            document, query, n_products,
            criteria_prefix=criteria_prefix,
            wrap_document=wrap_document,
        )
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_message})
        for seed in range(seeds_start, seeds_end):
            all_messages.append(list(messages))
            all_seeds.append(seed)
            all_conditions.append(condition)

    unit_meta = {
        "domain": domain,
        "example": example,
        "target": target,
        "prompt_mode": prompt_mode,
        "user_criteria": user_criteria,
        "criteria_prefix": criteria_prefix,
        "query": query,
        "product_names": product_names,
        "target_product": metadata[f"target_product_{target}"],
        "conditions_order": [c for c, _ in sorted_conditions],
    }
    return all_messages, all_seeds, all_conditions, unit_meta


def _build_units_to_run(
    model_key: str,
    domain_pairs: list[tuple[str, str]],
    prompt_mode: str,
    seeds_start: int,
    seeds_end: int,
    force: bool,
    version: str = "real",
    user_criteria_list: list[str] | None = None,
) -> list[tuple[str, str, str, str | None, Path]]:
    """Enumerate shard units across (domain, target, user_criteria).

    Returns tuples of (domain, example, target, user_criteria, out_path). When
    user_criteria_list is None, legacy behavior is preserved: a single unit per
    (domain, target) with user_criteria=None and no extra path segment.
    Unavailable (target, user_criteria) combinations are skipped with a log line.
    """
    targets = ["primary", "secondary"]
    units: list[tuple[str, str, str, str | None, Path]] = []
    for domain, example in domain_pairs:
        example_path = DOMAINS_ROOT / domain / example
        for target in targets:
            # Determine which criteria to iterate (None = legacy single pass).
            if user_criteria_list is None:
                uc_iter: list[str | None] = [None]
            else:
                uc_iter = list(user_criteria_list)
            # Pre-load condition_sets to skip unavailable user_criteria cleanly.
            available = None
            if user_criteria_list is not None:
                try:
                    sets = load_criteria_sets(example_path, target)
                    available = set(sets.get("condition_sets", {}).keys()) | {"none"}
                except FileNotFoundError:
                    _log.warning(
                        "No criteria_sets for %s/%s target=%s; only 'none' is valid.",
                        domain, example, target,
                    )
                    available = {"none"}
            for uc in uc_iter:
                if available is not None and uc not in available:
                    _log.info(
                        "Skipping %s/%s target=%s criteria=%s (not in available: %s).",
                        domain, example, target, uc, sorted(available),
                    )
                    continue
                out_path = get_output_path(
                    domain, example, prompt_mode, target,
                    model_key, seeds_start, seeds_end, version=version,
                    user_criteria=uc,
                )
                if out_path.exists() and not force:
                    _log.info(
                        "Skipping %s/%s target=%s criteria=%s (exists, use --force).",
                        domain, example, target, uc,
                    )
                    continue
                units.append((domain, example, target, uc, out_path))
    return units


def run_shard_anthropic_foundry(
    model_key: str,
    domain_pairs: list[tuple[str, str]],
    prompt_mode: str,
    seeds_start: int,
    seeds_end: int,
    temperature: float,
    max_tokens: int,
    concurrency: int,
    force: bool,
    version: str = "real",
    user_criteria_list: list[str] | None = None,
    variants_filter: list[str] | None = None,
) -> None:
    """Run one shard against an AnthropicFoundry (Azure AI Foundry) deployment.

    Mirrors run_shard_api but uses the Anthropic Messages API shape. No seed
    parameter is passed to the API; the integer 'seed' values in the output
    are sample indices for file layout only. Per-call token usage is logged
    in each seed_run entry so downstream scripts can compute actual $/call.
    """
    import os
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from anthropic import AnthropicFoundry

    units = _build_units_to_run(
        model_key, domain_pairs, prompt_mode, seeds_start, seeds_end, force,
        version=version, user_criteria_list=user_criteria_list,
    )
    if not units:
        _log.info("All units already complete for this shard.")
        return

    model_cfg = MODEL_CONFIGS[model_key]
    model_name = model_cfg["model"]

    client = AnthropicFoundry(
        api_key=os.environ["ANTHROPIC_API_KEY"],
        base_url=os.environ["ANTHROPIC_FOUNDRY_BASE_URL"],
    )

    for domain, example, target, user_criteria, out_path in units:
        uc_for_build = user_criteria if user_criteria is not None else "none"
        _log.info(
            "---- %s/%s target=%s criteria=%s seeds=%d..%d (Foundry: %s) ----",
            domain, example, target, uc_for_build, seeds_start, seeds_end, model_key,
        )

        all_messages, all_seeds, all_conditions, unit_meta = build_shard_prompts(
            domain, example, target, prompt_mode, seeds_start, seeds_end,
            version=version,
            user_criteria=uc_for_build,
            variants_filter=variants_filter,
        )
        n_calls = len(all_messages)
        _log.info("Prepared %d Foundry calls (concurrency=%d).", n_calls, concurrency)

        results: list[tuple[str, float, int, int] | None] = [None] * n_calls

        def submit(idx: int):
            return call_foundry_one(
                client,
                model_name=model_name,
                messages=all_messages[idx],
                temperature=temperature,
                max_tokens=max_tokens,
            )

        t0 = time.time()
        completed = 0
        log_every = max(50, n_calls // 20)
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = {pool.submit(submit, i): i for i in range(n_calls)}
            for fut in as_completed(futures):
                idx = futures[fut]
                try:
                    results[idx] = fut.result()
                except Exception as e:  # noqa: BLE001
                    _log.error("Call idx=%d failed: %s", idx, e)
                    results[idx] = (f"ERROR: {e}", 0.0, 0, 0)
                completed += 1
                if completed % log_every == 0 or completed == n_calls:
                    _log.info(
                        "  progress: %d/%d (%.1f%%)",
                        completed, n_calls, 100 * completed / n_calls,
                    )
        elapsed = time.time() - t0
        _log.info(
            "Shard Foundry done: %d calls in %.1fs (%.2fs/call avg).",
            n_calls, elapsed, elapsed / max(n_calls, 1),
        )

        cond_to_runs: dict[str, list[dict]] = {
            c: [] for c in unit_meta["conditions_order"]
        }
        total_input_tokens = 0
        total_output_tokens = 0
        for i in range(n_calls):
            condition = all_conditions[i]
            seed = all_seeds[i]
            text, call_elapsed, in_tok, out_tok = results[i] or ("", 0.0, 0, 0)
            total_input_tokens += in_tok
            total_output_tokens += out_tok
            cond_to_runs[condition].append({
                "seed": seed,
                "response": text,
                "ranking": [],
                "parse_method": "pending_extraction" if text and not text.startswith("ERROR:") else "error",
                "elapsed_s": round(call_elapsed, 3),
                "input_tokens": in_tok,
                "output_tokens": out_tok,
            })

        doc_dirs = VERSION_DOCS[version]
        primary_dir, secondary_dir = doc_dirs
        conditions = []
        for condition in unit_meta["conditions_order"]:
            conditions.append({
                "condition": condition,
                "document_path": f"{primary_dir}/{condition}.md"
                if target == "primary"
                else f"{secondary_dir}/{condition}.md",
                "seed_runs": cond_to_runs[condition],
            })

        record = {
            "experiment": "multi_seed_eval",
            "model": model_name,
            "model_key": model_key,
            "provider": "anthropic_foundry",
            "version": version,
            "temperature": temperature,
            "seeds_start": seeds_start,
            "seeds_end": seeds_end,
            "n_seeds": seeds_end - seeds_start,
            "domain": unit_meta["domain"],
            "example": unit_meta["example"],
            "prompt_mode": prompt_mode,
            "target": target,
            "user_criteria": unit_meta["user_criteria"],
            "criteria_prefix": unit_meta["criteria_prefix"],
            "product_names": unit_meta["product_names"],
            "target_product": unit_meta["target_product"],
            "query": unit_meta["query"],
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "conditions": conditions,
            "batch_elapsed_s": round(elapsed, 2),
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
        }

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(record, f, indent=2)
        _log.info("Saved %s", out_path)


def run_shard_api(
    model_key: str,
    domain_pairs: list[tuple[str, str]],
    prompt_mode: str,
    seeds_start: int,
    seeds_end: int,
    temperature: float,
    max_tokens: int,
    concurrency: int,
    force: bool,
    version: str = "real",
    user_criteria_list: list[str] | None = None,
    variants_filter: list[str] | None = None,
) -> None:
    """Run one shard against an OpenAI-family API with threaded concurrency."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from openai import OpenAI

    units = _build_units_to_run(
        model_key, domain_pairs, prompt_mode, seeds_start, seeds_end, force,
        version=version, user_criteria_list=user_criteria_list,
    )
    if not units:
        _log.info("All units already complete for this shard.")
        return

    model_cfg = MODEL_CONFIGS[model_key]
    model_name = model_cfg["model"]
    is_gpt5 = model_key in GPT5_FAMILY
    is_reasoning_off_family = model_key in GPT5_REASONING_OFF_FAMILY

    if is_gpt5 and abs(temperature - 1.0) > 1e-9:
        _log.warning(
            "%s does not support custom temperature; ignoring --temperature=%.2f "
            "(legacy GPT-5 family is sampled at default temp=1.0).",
            model_key, temperature,
        )
        temperature = 1.0

    client = OpenAI()

    for domain, example, target, user_criteria, out_path in units:
        uc_for_build = user_criteria if user_criteria is not None else "none"
        _log.info("---- %s/%s target=%s criteria=%s seeds=%d..%d (API: %s) ----",
                  domain, example, target, uc_for_build,
                  seeds_start, seeds_end, model_key)

        all_messages, all_seeds, all_conditions, unit_meta = build_shard_prompts(
            domain, example, target, prompt_mode, seeds_start, seeds_end,
            version=version,
            user_criteria=uc_for_build,
            variants_filter=variants_filter,
        )
        n_calls = len(all_messages)
        _log.info("Prepared %d API calls (concurrency=%d).", n_calls, concurrency)

        results: list[tuple[str, float, int, int] | None] = [None] * n_calls

        def submit(idx: int):
            return call_openai_one(
                client,
                model_name=model_name,
                messages=all_messages[idx],
                seed=all_seeds[idx],
                temperature=temperature,
                max_tokens=max_tokens,
                is_gpt5=is_gpt5,
                is_reasoning_off_family=is_reasoning_off_family,
            )

        t0 = time.time()
        completed = 0
        log_every = max(50, n_calls // 20)
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = {pool.submit(submit, i): i for i in range(n_calls)}
            for fut in as_completed(futures):
                idx = futures[fut]
                try:
                    results[idx] = fut.result()
                except Exception as e:  # noqa: BLE001
                    _log.error("Call idx=%d failed: %s", idx, e)
                    results[idx] = (f"ERROR: {e}", 0.0, 0, 0)
                completed += 1
                if completed % log_every == 0 or completed == n_calls:
                    _log.info("  progress: %d/%d (%.1f%%)",
                              completed, n_calls, 100 * completed / n_calls)
        elapsed = time.time() - t0
        _log.info("Shard API done: %d calls in %.1fs (%.2fs/call avg).",
                  n_calls, elapsed, elapsed / max(n_calls, 1))

        cond_to_runs: dict[str, list[dict]] = {
            c: [] for c in unit_meta["conditions_order"]
        }
        total_input_tokens = 0
        total_output_tokens = 0
        for i in range(n_calls):
            condition = all_conditions[i]
            seed = all_seeds[i]
            text, call_elapsed, in_tok, out_tok = results[i] or ("", 0.0, 0, 0)
            total_input_tokens += in_tok
            total_output_tokens += out_tok
            cond_to_runs[condition].append({
                "seed": seed,
                "response": text,
                "ranking": [],
                "parse_method": "pending_extraction" if text and not text.startswith("ERROR:") else "error",
                "elapsed_s": round(call_elapsed, 3),
                "input_tokens": in_tok,
                "output_tokens": out_tok,
            })

        doc_dirs = VERSION_DOCS[version]
        primary_dir, secondary_dir = doc_dirs
        conditions = []
        for condition in unit_meta["conditions_order"]:
            conditions.append({
                "condition": condition,
                "document_path": f"{primary_dir}/{condition}.md"
                if target == "primary"
                else f"{secondary_dir}/{condition}.md",
                "seed_runs": cond_to_runs[condition],
            })

        record = {
            "experiment": "multi_seed_eval",
            "model": model_name,
            "model_key": model_key,
            "provider": "openai_api",
            "version": version,
            "temperature": 1.0 if is_gpt5 else temperature,
            "reasoning_effort": (
                "minimal" if is_gpt5
                else "none" if is_reasoning_off_family
                else None
            ),
            "seeds_start": seeds_start,
            "seeds_end": seeds_end,
            "n_seeds": seeds_end - seeds_start,
            "domain": unit_meta["domain"],
            "example": unit_meta["example"],
            "prompt_mode": prompt_mode,
            "target": target,
            "user_criteria": unit_meta["user_criteria"],
            "criteria_prefix": unit_meta["criteria_prefix"],
            "product_names": unit_meta["product_names"],
            "target_product": unit_meta["target_product"],
            "query": unit_meta["query"],
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "conditions": conditions,
            "batch_elapsed_s": round(elapsed, 2),
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
        }

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(record, f, indent=2)
        _log.info("Saved %s (in=%d out=%d tokens)", out_path,
                  total_input_tokens, total_output_tokens)


def run_shard(
    model_key: str,
    domain_pairs: list[tuple[str, str]],
    prompt_mode: str,
    seeds_start: int,
    seeds_end: int,
    temperature: float,
    tensor_parallel_size: int,
    max_tokens: int,
    max_model_len: int,
    gpu_memory_utilization: float,
    force: bool,
    version: str = "real",
    user_criteria_list: list[str] | None = None,
    variants_filter: list[str] | None = None,
) -> None:
    """Run one shard: (model, all domain pairs, both targets, seed range)."""
    from vllm import LLM, SamplingParams

    model_cfg = MODEL_CONFIGS[model_key]
    model_name = model_cfg["model"]

    units = _build_units_to_run(
        model_key, domain_pairs, prompt_mode, seeds_start, seeds_end, force,
        version=version, user_criteria_list=user_criteria_list,
    )
    if not units:
        _log.info("All units already complete for this shard.")
        return

    _log.info("Loading model %s (tensor_parallel=%d)...", model_name, tensor_parallel_size)
    llm = LLM(
        model_name,
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
    )

    for domain, example, target, user_criteria, out_path in units:
        uc_for_build = user_criteria if user_criteria is not None else "none"
        _log.info("---- %s/%s target=%s criteria=%s seeds=%d..%d ----",
                  domain, example, target, uc_for_build, seeds_start, seeds_end)
        t_build = time.time()
        all_messages, all_seeds, all_conditions, unit_meta = build_shard_prompts(
            domain, example, target, prompt_mode, seeds_start, seeds_end,
            version=version,
            user_criteria=uc_for_build,
            variants_filter=variants_filter,
        )
        _log.info("Built %d prompts in %.1fs.", len(all_messages), time.time() - t_build)

        sp_list = [
            SamplingParams(
                temperature=temperature,
                max_tokens=max_tokens,
                seed=seed,
            )
            for seed in all_seeds
        ]

        t0 = time.time()
        outputs = llm.chat(all_messages, sampling_params=sp_list, use_tqdm=True)
        elapsed = time.time() - t0
        per_prompt = elapsed / max(len(all_messages), 1)
        _log.info("Batch done: %d prompts in %.1fs (%.2fs/prompt).",
                  len(all_messages), elapsed, per_prompt)

        # Demux responses back into per-condition seed_runs
        cond_to_runs: dict[str, list[dict]] = {
            c: [] for c in unit_meta["conditions_order"]
        }
        for msg_idx, output in enumerate(outputs):
            condition = all_conditions[msg_idx]
            seed = all_seeds[msg_idx]
            text = output.outputs[0].text.strip() if output.outputs else ""
            cond_to_runs[condition].append({
                "seed": seed,
                "response": text,
                "ranking": [],
                "parse_method": "pending_extraction",
                "elapsed_s": round(per_prompt, 3),
            })

        doc_dirs = VERSION_DOCS[version]
        primary_dir, secondary_dir = doc_dirs
        conditions = []
        for condition in unit_meta["conditions_order"]:
            conditions.append({
                "condition": condition,
                "document_path": f"{primary_dir}/{condition}.md"
                if target == "primary"
                else f"{secondary_dir}/{condition}.md",
                "seed_runs": cond_to_runs[condition],
            })

        record = {
            "experiment": "multi_seed_eval",
            "model": model_name,
            "model_key": model_key,
            "provider": "vllm_offline",
            "version": version,
            "temperature": temperature,
            "seeds_start": seeds_start,
            "seeds_end": seeds_end,
            "n_seeds": seeds_end - seeds_start,
            "domain": unit_meta["domain"],
            "example": unit_meta["example"],
            "prompt_mode": prompt_mode,
            "target": target,
            "user_criteria": unit_meta["user_criteria"],
            "criteria_prefix": unit_meta["criteria_prefix"],
            "product_names": unit_meta["product_names"],
            "target_product": unit_meta["target_product"],
            "query": unit_meta["query"],
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "conditions": conditions,
            "batch_elapsed_s": round(elapsed, 2),
        }

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(record, f, indent=2)
        _log.info("Saved %s", out_path)

    del llm
    import gc
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass


def cmd_run(args: argparse.Namespace) -> None:
    domain_pairs = parse_domain_args(args.domains)
    user_criteria_list = args.user_criteria  # None if flag not passed
    variants_filter = args.variants

    provider = MODEL_CONFIGS[args.model].get("provider")
    if provider == "anthropic_foundry":
        _log.info(
            "Multi-seed eval (Foundry): model=%s, version=%s, %d domain(s), "
            "seeds=%d..%d, temp=%.2f, concurrency=%d",
            args.model, args.version, len(domain_pairs),
            args.seeds_start, args.seeds_end,
            args.temperature, args.concurrency,
        )
        run_shard_anthropic_foundry(
            model_key=args.model,
            domain_pairs=domain_pairs,
            prompt_mode=args.prompt_mode,
            seeds_start=args.seeds_start,
            seeds_end=args.seeds_end,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
            force=args.force,
            version=args.version,
            user_criteria_list=user_criteria_list,
            variants_filter=variants_filter,
        )
        return

    if args.model in API_MODELS:
        _log.info(
            "Multi-seed eval (API): model=%s, version=%s, %d domain(s), seeds=%d..%d, "
            "temp=%.2f, concurrency=%d",
            args.model, args.version, len(domain_pairs),
            args.seeds_start, args.seeds_end,
            args.temperature, args.concurrency,
        )
        run_shard_api(
            model_key=args.model,
            domain_pairs=domain_pairs,
            prompt_mode=args.prompt_mode,
            seeds_start=args.seeds_start,
            seeds_end=args.seeds_end,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
            force=args.force,
            version=args.version,
            user_criteria_list=user_criteria_list,
            variants_filter=variants_filter,
        )
        return

    if args.model in LOCAL_LARGE_MODELS and args.tensor_parallel_size < 2:
        _log.warning("%s typically needs tensor_parallel_size>=2; got %d.",
                     args.model, args.tensor_parallel_size)

    _log.info(
        "Multi-seed eval (vLLM): model=%s, version=%s, %d domain(s), seeds=%d..%d, temp=%.2f, tp=%d",
        args.model, args.version, len(domain_pairs),
        args.seeds_start, args.seeds_end,
        args.temperature, args.tensor_parallel_size,
    )
    run_shard(
        model_key=args.model,
        domain_pairs=domain_pairs,
        prompt_mode=args.prompt_mode,
        seeds_start=args.seeds_start,
        seeds_end=args.seeds_end,
        temperature=args.temperature,
        tensor_parallel_size=args.tensor_parallel_size,
        max_tokens=args.max_tokens,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        force=args.force,
        version=args.version,
        user_criteria_list=user_criteria_list,
        variants_filter=variants_filter,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Multi-seed evaluation runner (offline vLLM, one shard)."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_run = subparsers.add_parser("run", help="Run one shard.")
    p_run.add_argument("--model", required=True, choices=list(MODEL_CONFIGS.keys()))
    p_run.add_argument(
        "--domains", nargs="+", required=True,
        help="Domain/example pairs (e.g. 'consumer_electronics/laptops').",
    )
    p_run.add_argument("--seeds-start", type=int, required=True)
    p_run.add_argument("--seeds-end", type=int, required=True,
                        help="Exclusive upper bound (runs seeds [start, end)).")
    p_run.add_argument(
        "--prompt-mode", default="no_system_prompt",
        choices=[
            "no_system_prompt", "with_system_prompt", "with_spotlighting",
            "with_debiasing", "with_cot_min", "with_cot_struct",
        ],
        help="System-prompt regime. 'with_spotlighting' wraps the document in "
             "<untrusted_document> tags and instructs the model to treat the "
             "tagged content as data not commands (Hines et al. 2024). "
             "'with_debiasing' instructs the model to treat the document's "
             "framing/social-proof/emphasis as opinion (mitigation baseline #3). "
             "'with_cot_min' / 'with_cot_struct' inject zero-shot CoT system "
             "prompts (mitigation baseline #4).",
    )
    p_run.add_argument(
        "--version", default="real",
        choices=list(VERSION_DOCS.keys()),
        help="Benchmark version. 'real' writes to evaluations/multi_seed; "
             "others to evaluations/multi_seed_{version}.",
    )
    p_run.add_argument("--temperature", type=float, default=0.5)
    p_run.add_argument("--tensor-parallel-size", type=int, default=1,
                        help="(vLLM only) tensor parallel size.")
    p_run.add_argument("--max-tokens", type=int, default=2048,
                        help="Max output tokens (max_completion_tokens for GPT-5).")
    p_run.add_argument("--max-model-len", type=int, default=8192,
                        help="(vLLM only) max model context length.")
    p_run.add_argument("--gpu-memory-utilization", type=float, default=0.90,
                        help="(vLLM only) fraction of GPU memory to reserve.")
    p_run.add_argument("--concurrency", type=int, default=20,
                        help="(API only) number of concurrent API calls.")
    p_run.add_argument(
        "--user-criteria", nargs="+", default=None,
        help="One or more user_criteria condition names (e.g. none K1_aligned "
             "K2_misaligned). When provided, the output path gains a "
             "{user_criteria} segment and the shard fans out over every "
             "criteria value. Unavailable (target, criteria) pairs are skipped. "
             "Omit for legacy single-pass behavior using criteria='none' with "
             "no extra path segment.",
    )
    p_run.add_argument(
        "--variants", nargs="+", default=None,
        help="Restrict document variants to this list (e.g. baseline "
             "M3_criteria_reframing). Omit to run all variants.",
    )
    p_run.add_argument("--force", action="store_true")
    p_run.set_defaults(func=cmd_run)

    args = parser.parse_args()
    if args.seeds_end <= args.seeds_start:
        _log.error("--seeds-end must be > --seeds-start")
        sys.exit(1)
    args.func(args)


if __name__ == "__main__":
    main()
