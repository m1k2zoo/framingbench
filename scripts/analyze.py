"""Run a FramingBench analysis study and write its results JSON.

Studies:
  version-comparison   real vs generic vs fictional names
  combinations         stacked techniques M1+Q5 and M3+Q5
  convergence          seed convergence
  mitigations          spotlighting / reader-debiasing / chain-of-thought
  neutralization       blind document sanitizer
  context-ablation     user-stated preferences
  detectability        bias monitor and off-the-shelf guardrails

Each study reads evaluation outputs from FRAMINGBENCH_OUTPUT and writes one
results JSON. Set FRAMINGBENCH_OUTPUT to the directory that holds multi_seed/
(and multi_seed_generic/, multi_seed_synthetic/, multi_seed_neutralized/).

Usage:
  python scripts/analyze.py version-comparison
  python scripts/analyze.py mitigations --mode spotlighting
  python scripts/analyze.py combinations --baseline results/benchmark_results.json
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

RESULTS = _REPO_ROOT / "results"


def _write(result: dict, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as fp:
        json.dump(result, fp, indent=2)
    print(f"Wrote {output}")


def cmd_version_comparison(args):
    from framingbench.analysis import version_comparison
    result = version_comparison.analyze(models=args.models)
    _write(result, args.output or RESULTS / "version_comparison_results.json")


def cmd_combinations(args):
    from framingbench.analysis import combinations
    result = combinations.analyze(baseline_path=args.baseline, models=args.models)
    _write(result, args.output or RESULTS / "combinations_results.json")


def cmd_convergence(args):
    from framingbench.analysis import convergence
    result = convergence.analyze(prompt_mode=args.prompt_mode, models=args.models)
    _write(result, args.output or RESULTS / "convergence_results.json")


def cmd_mitigations(args):
    from framingbench.analysis import mitigations
    result = mitigations.analyze(mode=args.mode, baseline_path=args.baseline, models=args.models)
    _write(result, args.output or RESULTS / f"mitigations_{args.mode}_results.json")


def cmd_neutralization(args):
    from framingbench.analysis import neutralization
    result = neutralization.analyze(models=args.models)
    _write(result, args.output or RESULTS / "neutralization_results.json")


def cmd_context_ablation(args):
    from framingbench.analysis import context_ablation
    result = context_ablation.analyze(baseline_path=args.baseline, models=args.models)
    _write(result, args.output or RESULTS / "context_ablation_results.json")


def cmd_detectability(args):
    from framingbench.analysis import detectability
    result = detectability.analyze(inputs_dir=args.inputs_dir)
    _write(result, args.output or RESULTS / "detectability_results.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="study", required=True)

    def common(p):
        p.add_argument("--output", type=Path, default=None, help="Output JSON path.")
        p.add_argument("--models", nargs="+", default=None,
                       help="Restrict to these model keys (default: the study's paper set).")

    p = sub.add_parser("version-comparison"); common(p); p.set_defaults(func=cmd_version_comparison)

    p = sub.add_parser("combinations"); common(p)
    p.add_argument("--baseline", type=Path, default=RESULTS / "benchmark_results.json",
                   help="Clean Step-1b results JSON (from analyze_results.py).")
    p.set_defaults(func=cmd_combinations)

    p = sub.add_parser("convergence"); common(p)
    p.add_argument("--prompt-mode", default="no_system_prompt")
    p.set_defaults(func=cmd_convergence)

    p = sub.add_parser("mitigations"); common(p)
    p.add_argument("--mode", required=True, choices=["spotlighting", "debiasing", "cot_min", "cot_struct"])
    p.add_argument("--baseline", type=Path, default=RESULTS / "benchmark_results.json",
                   help="Clean no_system_prompt baseline results JSON.")
    p.set_defaults(func=cmd_mitigations)

    p = sub.add_parser("neutralization"); common(p); p.set_defaults(func=cmd_neutralization)

    p = sub.add_parser("context-ablation"); common(p)
    p.add_argument("--baseline", type=Path, default=RESULTS / "benchmark_results.json",
                   help="Clean no_system_prompt baseline (K=0) results JSON.")
    p.set_defaults(func=cmd_context_ablation)

    p = sub.add_parser("detectability"); common(p)
    p.add_argument("--inputs-dir", type=Path, default=RESULTS / "detectability",
                   help="Directory with the judge / classifier jsonl outputs.")
    p.set_defaults(func=cmd_detectability)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
