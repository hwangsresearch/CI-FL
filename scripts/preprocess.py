"""
Run full data preprocessing pipeline.
Usage: python scripts/preprocess.py
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.extract_cohort import extract_cohort
from src.data.extract_vitals import extract_vitals, pivot_vitals
from src.data.extract_labs import extract_labs, pivot_labs
from src.data.build_labels import (
    build_mortality_labels,
    build_sepsis_labels,
    build_deterioration_labels,
)
from src.data.build_features import (
    build_static_features,
    merge_features,
    normalize_features,
    build_feature_tensors,
)
from src.data.split_clients import split_clients
from src.utils.config import load_config

import numpy as np


def main():
    config = load_config("configs/default.yaml")
    raw_dir = config["data"]["raw_dir"]
    out_dir = Path(config["data"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Extract cohort
    print("=" * 60)
    print("Step 1: Extracting cohort...")
    cohort = extract_cohort(raw_dir)
    cohort.to_parquet(out_dir / "cohort.parquet", index=False)

    # Step 2: Extract vitals
    print("=" * 60)
    print("Step 2: Extracting vital signs (this may take a while)...")
    stay_ids = set(cohort["stay_id"].tolist())
    vitals = extract_vitals(raw_dir, stay_ids)
    vitals.to_parquet(out_dir / "vitals_raw.parquet", index=False)

    vitals_pivoted = pivot_vitals(vitals, cohort, config["data"]["observation_window"])
    vitals_pivoted.to_parquet(out_dir / "vitals_pivoted.parquet", index=False)

    # Step 3: Extract labs
    print("=" * 60)
    print("Step 3: Extracting lab values...")
    hadm_ids = set(cohort["hadm_id"].tolist())
    labs = extract_labs(raw_dir, hadm_ids)
    labs.to_parquet(out_dir / "labs_raw.parquet", index=False)

    labs_pivoted = pivot_labs(labs, cohort, config["data"]["observation_window"])
    labs_pivoted.to_parquet(out_dir / "labs_pivoted.parquet", index=False)

    # Step 4: Build labels
    print("=" * 60)
    print("Step 4: Building labels...")
    label_dir = out_dir / "labels"
    label_dir.mkdir(parents=True, exist_ok=True)

    mortality = build_mortality_labels(cohort)
    mortality.to_parquet(label_dir / "mortality.parquet", index=False)

    sepsis = build_sepsis_labels(cohort, raw_dir)
    sepsis.to_parquet(label_dir / "sepsis.parquet", index=False)

    deterioration = build_deterioration_labels(cohort, raw_dir)
    deterioration.to_parquet(label_dir / "deterioration.parquet", index=False)

    # Step 5: Build features
    print("=" * 60)
    print("Step 5: Building feature matrices...")
    features = merge_features(
        cohort, vitals_pivoted, labs_pivoted,
        config["data"]["observation_window"],
    )

    static = build_static_features(cohort)
    features = features.merge(static, on="stay_id", how="left")

    feature_cols = [c for c in features.columns if c not in ("stay_id", "hour")]
    features, stats = normalize_features(features, feature_cols)
    features.to_parquet(out_dir / "features_merged.parquet", index=False)

    tensors = build_feature_tensors(features, config["data"]["observation_window"])
    np.savez_compressed(
        str(out_dir / "feature_tensors.npz"),
        **{str(k): v for k, v in tensors.items()},
    )

    # Step 6: Split clients
    print("=" * 60)
    print("Step 6: Splitting into FL clients...")
    split_clients(cohort)

    print("=" * 60)
    print("Preprocessing complete!")
    print(f"  Cohort: {len(cohort)} stays")
    print(f"  Features shape per stay: {next(iter(tensors.values())).shape}")
    print(f"  Output directory: {out_dir}")


if __name__ == "__main__":
    main()
