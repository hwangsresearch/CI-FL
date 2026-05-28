#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_processed_dataset
from src.partitioning import get_or_create_partitions, summarize_partitions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--task", default="mortality")
    parser.add_argument("--label_col", default=None)
    parser.add_argument("--feature_cols", default="auto")
    parser.add_argument("--N", type=int, required=True)
    parser.add_argument("--alpha_dir", type=float, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--partition_dir", default="partitions")
    parser.add_argument("--min_client_samples", type=int, default=8)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    ds = load_processed_dataset(args.data_path, args.task, args.label_col, args.feature_cols, args.seed, debug=args.debug)
    root = Path(__file__).resolve().parents[1]
    parts = get_or_create_partitions(
        ds.y_train,
        ds.dataset_name,
        ds.task,
        args.N,
        args.alpha_dir,
        args.seed,
        root / args.partition_dir,
        args.min_client_samples,
    )
    summary = summarize_partitions(parts, ds.y_train, min_samples=args.min_client_samples)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

