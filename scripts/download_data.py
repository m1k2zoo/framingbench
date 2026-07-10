"""Download the FramingBench documents from HuggingFace.

Fetches the document tree from the framingbench/framingbench dataset into a
local folder and prints the FRAMINGBENCH_DATA path to export. The evaluation
scripts read documents and metadata from that path.

Usage:
    python scripts/download_data.py --dest data
    export FRAMINGBENCH_DATA=$(pwd)/data/documents
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", default="data",
                   help="Local folder to download into (default: data).")
    p.add_argument("--repo", default="framingbench/framingbench",
                   help="HuggingFace dataset repo id.")
    args = p.parse_args()

    from huggingface_hub import snapshot_download

    local = snapshot_download(
        repo_id=args.repo,
        repo_type="dataset",
        local_dir=args.dest,
        allow_patterns=["documents/**"],
    )
    data_root = Path(local) / "documents"
    print(f"\nDownloaded to {local}")
    print(f"Set the dataset path with:\n\n    export FRAMINGBENCH_DATA={data_root.resolve()}\n")


if __name__ == "__main__":
    main()
