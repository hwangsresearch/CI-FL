#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import inspect_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--task", default="mortality")
    parser.add_argument("--label_col", default=None)
    parser.add_argument("--feature_cols", default="auto")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    info = inspect_dataset(args.data_path, task=args.task, label_col=args.label_col, feature_cols=args.feature_cols, debug=args.debug)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
