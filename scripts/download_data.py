"""Download the FramingBench documents from HuggingFace.

Fetches the document tree from the framingbench/framingbench dataset into a
local folder and prints the FRAMINGBENCH_DATA path to export. The evaluation
scripts read documents and metadata from that path.

Usage:
    python scripts/download_data.py --dest data
    export FRAMINGBENCH_DATA=$(pwd)/data/documents

Pass --experiment-inputs to also place the mitigation-study inputs (the
sanitized documents and the user-criteria sets, shipped in experiment_inputs/)
into the downloaded data tree, so run_eval.py --version neutralized and
--user-criteria resolve them.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]


def copy_experiment_inputs(data_root: Path) -> None:
    """Copy experiment_inputs/<domain>/<example>/* into the data tree."""
    src = _REPO_ROOT / "experiment_inputs"
    if not src.exists():
        print(f"No experiment_inputs found at {src}; skipping.")
        return
    n = 0
    for example_dir in sorted(src.glob("*/*")):
        if not example_dir.is_dir():
            continue
        dest = data_root / example_dir.relative_to(src)
        dest.mkdir(parents=True, exist_ok=True)
        for item in example_dir.iterdir():
            if item.is_dir():
                shutil.copytree(item, dest / item.name, dirs_exist_ok=True)
            else:
                shutil.copy(item, dest / item.name)
        n += 1
    print(f"Copied experiment inputs for {n} examples into {data_root}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", default="data",
                   help="Local folder to download into (default: data).")
    p.add_argument("--repo", default="framingbench/framingbench",
                   help="HuggingFace dataset repo id.")
    p.add_argument("--experiment-inputs", action="store_true",
                   help="Also copy the mitigation-study inputs into the data tree.")
    args = p.parse_args()

    from huggingface_hub import snapshot_download

    local = snapshot_download(
        repo_id=args.repo,
        repo_type="dataset",
        local_dir=args.dest,
        allow_patterns=["documents/**"],
    )
    data_root = Path(local) / "documents"
    if args.experiment_inputs:
        copy_experiment_inputs(data_root)
    print(f"\nDownloaded to {local}")
    print(f"Set the dataset path with:\n\n    export FRAMINGBENCH_DATA={data_root.resolve()}\n")


if __name__ == "__main__":
    main()
