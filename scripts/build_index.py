from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cbir_system import CBIRConfig, build_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the CBIR SQLite index and artifacts.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("image"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = CBIRConfig(dataset_dir=args.dataset_dir, artifacts_dir=args.artifacts_dir)
    report = build_index(config=config)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
