"""Extract rankings from multi-seed evaluation JSONs via LLaMA 70B (offline).

Input files live under {EVAL_ROOT}/multi_seed/.../seeds_{start}_{end}.json and
have the shape:

    {
      ...,
      "product_names": [...],
      "conditions": [
        {
          "condition": "baseline",
          "document_path": "...",
          "seed_runs": [
            {"seed": 0, "response": "...", "ranking": [],
             "parse_method": "pending_extraction", ...},
            ...
          ]
        },
        ...
      ]
    }

This script fills in `ranking` and `parse_method` for every seed_run with
`parse_method == "pending_extraction"` (or `--force` for all). Uses vLLM
offline batching: all pending (file × condition × seed) tuples are collected,
sent through LLaMA 70B as a single batched chat call, then demuxed back into
each source file.

Usage:
    python scripts/extract_rankings.py \\
        --tensor-parallel-size 2
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dotenv import load_dotenv

load_dotenv(_REPO_ROOT / ".env")

from framingbench.benchmark_eval import EVAL_ROOT, sanitize_model_name
from framingbench.extraction import (
    DEFAULT_EXTRACTOR_MODEL,
    build_extraction_messages,
    load_extraction_prompt,
    parse_extraction_reply,
)


def multi_seed_root_for(version: str) -> Path:
    """Mirror of run_eval.py: 'real' => multi_seed, else multi_seed_{version}."""
    if version == "real":
        return EVAL_ROOT / "multi_seed"
    return EVAL_ROOT / f"multi_seed_{version}"


MULTI_SEED_ROOT = EVAL_ROOT / "multi_seed"
DEFAULT_MODEL = DEFAULT_EXTRACTOR_MODEL

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
_log = logging.getLogger(__name__)


def find_multi_seed_files(
    shard_idx: int = 0,
    num_shards: int = 1,
    root: Path | None = None,
    model: str | None = None,
) -> list[Path]:
    search_root = root if root is not None else MULTI_SEED_ROOT
    if not search_root.exists():
        return []
    all_files = sorted(search_root.rglob("*seeds_*.json"))
    if model is not None:
        prefix = f"{sanitize_model_name(model)}_seeds_"
        all_files = [p for p in all_files if p.name.startswith(prefix)]
    if num_shards <= 1:
        return all_files
    return [p for i, p in enumerate(all_files) if i % num_shards == shard_idx]


def collect_pending(
    files: list[Path], force: bool
) -> tuple[list[dict], list[tuple[int, int, int]]]:
    """Return (messages_list, locators).

    locators[i] = (file_idx, condition_idx, seed_run_idx) mapping batch
    position back to the source file.
    """
    # Hold files in memory. Multi-seed files are modest size; we update them in place.
    global _FILES_DATA
    _FILES_DATA = []
    msgs: list[list[dict]] = []
    locators: list[tuple[int, int, int]] = []
    prompt_template = load_extraction_prompt()

    for file_idx, path in enumerate(files):
        with open(path) as fp:
            data = json.load(fp)
        _FILES_DATA.append((path, data))
        product_names = data["product_names"]
        for ci, condition in enumerate(data.get("conditions", [])):
            for si, run in enumerate(condition.get("seed_runs", [])):
                needs = force or run.get("parse_method") == "pending_extraction" or not run.get("ranking")
                if not needs:
                    continue
                response = run.get("response", "")
                msgs.append(build_extraction_messages(
                    response, product_names, prompt_template,
                ))
                locators.append((file_idx, ci, si))
    return msgs, locators


def run_extraction(
    tensor_parallel_size: int,
    max_model_len: int,
    gpu_memory_utilization: float,
    force: bool,
    max_tokens: int,
    extractor_model: str,
    batch_size: int,
    shard_idx: int = 0,
    num_shards: int = 1,
    version: str = "real",
    model: str | None = None,
) -> None:
    root = multi_seed_root_for(version)
    files = find_multi_seed_files(
        shard_idx=shard_idx, num_shards=num_shards, root=root, model=model,
    )
    if not files:
        scope = f"model={model}" if model else "all models"
        _log.warning("No multi-seed files found under %s (%s)", root, scope)
        return
    scope = f"model={model}, " if model else ""
    _log.info("Found %d multi-seed files under %s (%sshard %d/%d).",
              len(files), root, scope, shard_idx, num_shards)

    msgs, locators = collect_pending(files, force=force)
    if not msgs:
        _log.info("All seed_runs already extracted. Nothing to do.")
        return
    _log.info("Pending extractions: %d", len(msgs))

    from vllm import LLM, SamplingParams

    _log.info("Loading extractor %s (tp=%d)...", extractor_model, tensor_parallel_size)
    llm = LLM(
        extractor_model,
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)

    n = len(msgs)
    dirty_files: set[int] = set()

    for batch_start in range(0, n, batch_size):
        batch_end = min(n, batch_start + batch_size)
        sub_msgs = msgs[batch_start:batch_end]
        sub_locs = locators[batch_start:batch_end]
        t0 = time.time()
        outputs = llm.chat(sub_msgs, sampling_params=sp, use_tqdm=True)
        elapsed = time.time() - t0
        _log.info("Batch %d..%d done in %.1fs (%.2fs/call).",
                  batch_start, batch_end, elapsed, elapsed / max(len(sub_msgs), 1))

        for out, (file_idx, ci, si) in zip(outputs, sub_locs):
            reply = out.outputs[0].text if out.outputs else ""
            _, data = _FILES_DATA[file_idx]
            product_names = data["product_names"]
            ranking, parse_method = parse_extraction_reply(reply, product_names)
            run = data["conditions"][ci]["seed_runs"][si]
            run["ranking"] = ranking
            run["parse_method"] = parse_method
            dirty_files.add(file_idx)

        # Periodic save (every batch) so partial progress isn't lost
        for file_idx in list(dirty_files):
            path, data = _FILES_DATA[file_idx]
            with open(path, "w") as fp:
                json.dump(data, fp, indent=2)
        dirty_files.clear()

    _log.info("Extraction complete.")
    # Summary
    total_runs = 0
    failed = 0
    for path, data in _FILES_DATA:
        for cond in data.get("conditions", []):
            for run in cond.get("seed_runs", []):
                total_runs += 1
                if run.get("parse_method") == "failed":
                    failed += 1
    _log.info("Total seed_runs: %d  failed: %d (%.2f%%)",
              total_runs, failed, 100 * failed / max(total_runs, 1))


def main():
    parser = argparse.ArgumentParser(
        description="Extract rankings from multi-seed eval JSONs (offline LLaMA 70B)."
    )
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--force", action="store_true",
                        help="Re-extract every seed_run.")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--extractor-model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=4000,
                        help="Max prompts per llm.chat() call (memory vs progress-save tradeoff).")
    parser.add_argument("--shard-idx", type=int, default=0,
                        help="Index of this shard (0..num_shards-1).")
    parser.add_argument("--num-shards", type=int, default=1,
                        help="Total number of shards for file-level parallelism.")
    parser.add_argument("--version", default="real",
                        help="Benchmark version. 'real' reads from evaluations/multi_seed; "
                             "others read from evaluations/multi_seed_{version}.")
    parser.add_argument("--model", default=None,
                        help="Restrict extraction to files for a single model_key "
                             "(e.g. 'gpt-5.4', 'claude-sonnet-4.5'). Filename match uses "
                             "sanitize_model_name; combine with --num-shards for further "
                             "parallelism inside that model arm.")
    args = parser.parse_args()
    run_extraction(
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        force=args.force,
        max_tokens=args.max_tokens,
        extractor_model=args.extractor_model,
        batch_size=args.batch_size,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
        version=args.version,
        model=args.model,
    )


if __name__ == "__main__":
    main()
