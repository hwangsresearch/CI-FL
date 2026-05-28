"""
eICU-CRD full preprocessing pipeline.

Usage:
    python scripts/preprocess_eicu.py

Expects raw eICU data in data/eicu/ (csv or csv.gz).
Outputs processed data to data/eicu_processed/.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from src.data.eicu.extract_cohort import extract_cohort
from src.data.eicu.extract_vitals import (
    extract_vitals_periodic, extract_vitals_aperiodic, pivot_vitals,
)
from src.data.eicu.extract_labs import extract_labs, pivot_labs
from src.data.eicu.build_labels import build_mortality_labels, build_sepsis_labels
from src.data.eicu.split_clients import split_clients
from src.data.build_features import (
    build_static_features, normalize_features, build_feature_tensors,
)


# Standard feature columns (same as MIMIC-IV pipeline for model compatibility)
# We keep the same 28 features: 15 vitals + 11 labs + 2 demographics
STANDARD_VITALS = [
    "heart_rate", "sbp_arterial", "sbp_noninvasive",
    "dbp_arterial", "dbp_noninvasive", "mbp_arterial", "mbp_noninvasive",
    "resp_rate", "spo2", "temperature_f", "temperature_c",
    "gcs_eye", "gcs_verbal", "gcs_motor",
]
STANDARD_LABS = [
    "lactate", "creatinine", "bilirubin_total", "platelet", "wbc",
    "hemoglobin", "bicarbonate", "glucose", "sodium", "potassium", "bun",
]
STANDARD_STATIC = ["anchor_age", "gender_M", "gender_F"]
ALL_FEATURES = STANDARD_VITALS + STANDARD_LABS + STANDARD_STATIC


def merge_and_align_features(
    cohort, vitals_pivoted, labs_pivoted, observation_window=24,
):
    """
    Merge vitals + labs and align columns to match MIMIC-IV feature set.
    Missing features (e.g. sbp_noninvasive if not in eICU) are filled with 0.
    """
    stay_ids = cohort["stay_id"].unique()
    hours = list(range(observation_window))

    grid = pd.DataFrame(
        [(sid, h) for sid in stay_ids for h in hours],
        columns=["stay_id", "hour"],
    )

    features = grid.merge(vitals_pivoted, on=["stay_id", "hour"], how="left")
    features = features.merge(labs_pivoted, on=["stay_id", "hour"], how="left")

    # Add static features
    static = pd.DataFrame({
        "stay_id": cohort["stay_id"],
        "anchor_age": cohort["anchor_age"],
        "gender_M": (cohort["gender"] == "M").astype(float),
        "gender_F": (cohort["gender"] == "F").astype(float),
    })
    features = features.merge(static, on="stay_id", how="left")

    # Ensure all standard columns exist
    for col in ALL_FEATURES:
        if col not in features.columns:
            features[col] = 0.0

    # Keep only standard columns + index
    features = features[["stay_id", "hour"] + ALL_FEATURES]

    # Forward-fill, backward-fill, zero-fill
    features = features.sort_values(["stay_id", "hour"])
    features[ALL_FEATURES] = features.groupby("stay_id")[ALL_FEATURES].ffill()
    features[ALL_FEATURES] = features.groupby("stay_id")[ALL_FEATURES].bfill()
    features[ALL_FEATURES] = features[ALL_FEATURES].fillna(0)

    return features


def main():
    raw_dir = "data/eicu-crd/2.0"
    out_dir = Path("data/eicu_processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Cohort
    print("=" * 60)
    print("Step 1: Extracting eICU cohort...")
    cohort = extract_cohort(raw_dir)
    cohort.to_parquet(out_dir / "cohort.parquet", index=False)

    stay_ids = set(cohort["stay_id"].tolist())

    # Step 2: Vitals
    print("=" * 60)
    print("Step 2: Extracting vital signs...")
    periodic = extract_vitals_periodic(raw_dir, stay_ids)
    aperiodic = extract_vitals_aperiodic(raw_dir, stay_ids)
    vitals = pd.concat([periodic, aperiodic], ignore_index=True)
    vitals_pivoted = pivot_vitals(vitals)
    vitals_pivoted.to_parquet(out_dir / "vitals_pivoted.parquet", index=False)

    # Step 3: Labs
    print("=" * 60)
    print("Step 3: Extracting lab values...")
    labs = extract_labs(raw_dir, stay_ids)
    labs_pivoted = pivot_labs(labs)
    labs_pivoted.to_parquet(out_dir / "labs_pivoted.parquet", index=False)

    # Step 4: Labels
    print("=" * 60)
    print("Step 4: Building labels...")
    label_dir = out_dir / "labels"
    label_dir.mkdir(parents=True, exist_ok=True)

    mortality = build_mortality_labels(cohort)
    mortality.to_parquet(label_dir / "mortality.parquet", index=False)

    sepsis = build_sepsis_labels(cohort, raw_dir)
    sepsis.to_parquet(label_dir / "sepsis.parquet", index=False)

    # Step 5: Features (aligned to MIMIC-IV 28 features)
    print("=" * 60)
    print("Step 5: Building feature matrices...")
    features = merge_and_align_features(cohort, vitals_pivoted, labs_pivoted)

    # Normalize
    features, stats = normalize_features(features, ALL_FEATURES)
    features.to_parquet(out_dir / "features_merged.parquet", index=False)

    # Build tensors
    tensors = build_feature_tensors(features, observation_window=24)
    np.savez_compressed(
        str(out_dir / "feature_tensors.npz"),
        **{str(k): v for k, v in tensors.items()},
    )

    # Step 6: Split clients
    print("=" * 60)
    print("Step 6: Splitting into FL clients...")
    import pickle
    metadata = split_clients(cohort)
    client_dir = out_dir / "clients"
    client_dir.mkdir(parents=True, exist_ok=True)
    with open(client_dir / "client_metadata.pkl", "wb") as f:
        pickle.dump(metadata, f)

    print("=" * 60)
    print("eICU Preprocessing complete!")
    print(f"  Cohort: {len(cohort)} stays")
    if tensors:
        sample = next(iter(tensors.values()))
        print(f"  Features shape per stay: {sample.shape}")
    print(f"  Clients: {len(metadata['clients'])}")
    print(f"  Output: {out_dir}")


if __name__ == "__main__":
    main()
