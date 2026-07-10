"""Produce the inputs for the FramingBench studies that need generation.

Subcommands:
  criteria     generate the user-criteria sets for the context-ablation study
               (deterministic, rule-based over extraction.json; no model)
  neutralize   sanitize every document with Llama 3.1 70B for the blind
               sanitizer study (GPU via vLLM)
  judge        score documents with an LLM bias monitor for the detectability
               study (gpt-5 / gpt-5-mini / llama-3.1-70b)
  guardrails   score documents with off-the-shelf classifiers (needs the
               framingbench[detect] extra)

The generated criteria sets and sanitized documents are also shipped in
experiment_inputs/, so these subcommands are for regeneration and transparency.

Usage:
  python scripts/run_study.py criteria
  python scripts/run_study.py neutralize --tensor-parallel-size 2
  python scripts/run_study.py judge --judge gpt-5-mini
  python scripts/run_study.py guardrails
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dotenv import load_dotenv

load_dotenv(_REPO_ROOT / ".env")


def cmd_criteria(args):
    from framingbench.analysis import context_ablation
    context_ablation.generate_criteria(domains=args.domains)


def cmd_neutralize(args):
    from framingbench.analysis import neutralization
    neutralization.sanitize(
        domains=args.domains,
        tensor_parallel_size=args.tensor_parallel_size,
    )


def cmd_judge(args):
    from framingbench.analysis import detectability
    detectability.judge(
        judge=args.judge,
        output_dir=args.output_dir,
        tensor_parallel_size=args.tensor_parallel_size,
    )


def cmd_guardrails(args):
    from framingbench.analysis import detectability
    detectability.guardrails(output_dir=args.output_dir)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("criteria")
    p.add_argument("--domains", nargs="+", default=None, help="domain/example pairs (default: all).")
    p.set_defaults(func=cmd_criteria)

    p = sub.add_parser("neutralize")
    p.add_argument("--domains", nargs="+", default=None, help="domain/example pairs (default: all).")
    p.add_argument("--tensor-parallel-size", type=int, default=2)
    p.set_defaults(func=cmd_neutralize)

    p = sub.add_parser("judge")
    p.add_argument("--judge", required=True, choices=["gpt-5", "gpt-5-mini", "llama-3.1-70b"])
    p.add_argument("--output-dir", type=Path, default=_REPO_ROOT / "results" / "detectability")
    p.add_argument("--tensor-parallel-size", type=int, default=2)
    p.set_defaults(func=cmd_judge)

    p = sub.add_parser("guardrails")
    p.add_argument("--output-dir", type=Path, default=_REPO_ROOT / "results" / "detectability")
    p.set_defaults(func=cmd_guardrails)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
