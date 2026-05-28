#!/usr/bin/env python
"""Build the raw 48h time-series tensor from MIMIC-IV for the Transformer experiments.

Writes a single .npz with:
  - X: (N_stays, 48, 22) hourly-binned vitals and labs
  - y_mortality, y_sepsis: per-stay binary labels
  - stay_ids: the corresponding ICU stay identifiers
  - variable_names: the 22 column names in the order they appear in X
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# Variable definitions (matching the paper)

CHARTEVENT_ITEMS = {
    220045: "heart_rate",
    220179: "sbp",
    220180: "dbp",
    220181: "mbp",
    220210: "resp_rate",
    223761: "temp_f",
    223762: "temp_c",
    220277: "spo2",
    220739: "gcs_eye",
    223900: "gcs_verbal",
    223901: "gcs_motor",
}

LAB_ITEMS = {
    50868: "anion_gap",
    50882: "bicarbonate",
    50912: "creatinine",
    50931: "glucose",
    50983: "sodium",
    50971: "potassium",
    51222: "hemoglobin",
    51301: "wbc",
    51265: "platelet",
    50813: "lactate",
    51006: "bun",
}

# Fahrenheit readings get converted to Celsius and collapsed into a single
# "temperature" column.
FINAL_VARIABLES = [
    "heart_rate", "sbp", "dbp", "mbp", "resp_rate", "temperature",
    "spo2", "gcs_eye", "gcs_verbal", "gcs_motor",
    "anion_gap", "bicarbonate", "creatinine", "glucose", "sodium",
    "potassium", "hemoglobin", "wbc", "platelet", "lactate", "bun",
]
# Age is appended as the 22nd variable.
ALL_VARIABLES = FINAL_VARIABLES + ["age"]

SEPSIS_ICD9 = ("99591", "99592", "78552")
SEPSIS_ICD10_PREFIX = ("A40", "A41", "R6520", "R6521")

N_HOURS = 48
N_VARS = len(ALL_VARIABLES)  # 22


def _read_csv(path: Path, **kwargs) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, low_memory=False, **kwargs)


def _build_base(mimic_root: Path) -> pd.DataFrame:
    """Return one row per ICU stay with mortality and sepsis labels attached."""
    icu = mimic_root / "icu"
    hosp = mimic_root / "hosp"

    stays = _read_csv(icu / "icustays.csv.gz", parse_dates=["intime", "outtime"])
    admissions = _read_csv(
        hosp / "admissions.csv.gz",
        usecols=["subject_id", "hadm_id", "hospital_expire_flag"],
    )
    patients = _read_csv(hosp / "patients.csv.gz", usecols=["subject_id", "anchor_age"])

    df = stays.merge(admissions, on=["subject_id", "hadm_id"], how="inner")
    df = df.merge(patients, on="subject_id", how="left")
    df["y_mortality"] = df["hospital_expire_flag"].astype(int)
    df["age"] = pd.to_numeric(df["anchor_age"], errors="coerce").fillna(0).astype(float)

    # Sepsis labels come from the ICD-9/10 diagnosis codes.
    dx = _read_csv(hosp / "diagnoses_icd.csv.gz", usecols=["hadm_id", "icd_code", "icd_version"])
    dx["icd_code"] = dx["icd_code"].astype(str).str.replace(".", "", regex=False).str.upper()

    def _is_sepsis(code, ver):
        code = str(code)
        try:
            ver = int(ver)
        except Exception:
            ver = 0
        if ver == 9:
            return code in SEPSIS_ICD9
        if ver == 10:
            return any(code.startswith(p) for p in SEPSIS_ICD10_PREFIX)
        return code in SEPSIS_ICD9 or any(code.startswith(p) for p in SEPSIS_ICD10_PREFIX)

    dx["_sep"] = [_is_sepsis(c, v) for c, v in zip(dx["icd_code"], dx["icd_version"])]
    sepsis = dx.groupby("hadm_id")["_sep"].max().astype(int).rename("y_sepsis").reset_index()
    df = df.merge(sepsis, on="hadm_id", how="left")
    df["y_sepsis"] = df["y_sepsis"].fillna(0).astype(int)

    return df[["stay_id", "hadm_id", "subject_id", "intime", "outtime",
               "y_mortality", "y_sepsis", "age"]].drop_duplicates("stay_id")


def _extract_chartevents(chart_path: Path, stays: pd.DataFrame, chunksize: int) -> pd.DataFrame:
    """Pull the first 48h of chartevents as a long-form (stay_id, hour, variable, value) table."""
    windows = stays[["stay_id", "intime"]].copy()
    windows["end48"] = windows["intime"] + pd.Timedelta(hours=N_HOURS)
    item_ids = set(CHARTEVENT_ITEMS)

    rows = []
    for chunk in tqdm(pd.read_csv(chart_path, usecols=["stay_id", "itemid", "charttime", "valuenum"],
                                   parse_dates=["charttime"], chunksize=chunksize, low_memory=False),
                      desc="chartevents"):
        chunk = chunk[chunk["itemid"].isin(item_ids)].dropna(subset=["valuenum"])
        if chunk.empty:
            continue
        chunk["valuenum"] = pd.to_numeric(chunk["valuenum"], errors="coerce")
        chunk = chunk.dropna(subset=["valuenum"])
        merged = chunk.merge(windows, on="stay_id", how="inner")
        merged = merged[(merged["charttime"] >= merged["intime"]) &
                        (merged["charttime"] < merged["end48"])]
        if merged.empty:
            continue
        merged["hour"] = ((merged["charttime"] - merged["intime"]).dt.total_seconds() / 3600).astype(int).clip(0, N_HOURS - 1)
        merged["variable"] = merged["itemid"].map(CHARTEVENT_ITEMS)
        # Convert Fahrenheit rows to Celsius so both temperature feeds are comparable.
        is_f = merged["variable"] == "temp_f"
        merged.loc[is_f, "valuenum"] = (merged.loc[is_f, "valuenum"] - 32) * 5 / 9
        merged["variable"] = merged["variable"].replace({"temp_f": "temperature", "temp_c": "temperature"})
        rows.append(merged[["stay_id", "hour", "variable", "valuenum"]])

    if not rows:
        return pd.DataFrame(columns=["stay_id", "hour", "variable", "valuenum"])
    return pd.concat(rows, ignore_index=True)


def _extract_labevents(lab_path: Path, stays: pd.DataFrame, chunksize: int) -> pd.DataFrame:
    """Pull the first 48h of labevents as a long-form table."""
    # Labs live at the hospital-admission level rather than the ICU stay, so we
    # carry hadm_id through and then resolve back to stay_id.
    windows = stays[["stay_id", "hadm_id", "intime"]].copy()
    windows["end48"] = windows["intime"] + pd.Timedelta(hours=N_HOURS)
    item_ids = set(LAB_ITEMS)

    rows = []
    for chunk in tqdm(pd.read_csv(lab_path, usecols=["hadm_id", "itemid", "charttime", "valuenum"],
                                   parse_dates=["charttime"], chunksize=chunksize, low_memory=False),
                      desc="labevents"):
        chunk = chunk[chunk["itemid"].isin(item_ids)].dropna(subset=["valuenum"])
        if chunk.empty:
            continue
        chunk["valuenum"] = pd.to_numeric(chunk["valuenum"], errors="coerce")
        chunk = chunk.dropna(subset=["valuenum"])
        merged = chunk.merge(windows, on="hadm_id", how="inner")
        merged = merged[(merged["charttime"] >= merged["intime"]) &
                        (merged["charttime"] < merged["end48"])]
        if merged.empty:
            continue
        merged["hour"] = ((merged["charttime"] - merged["intime"]).dt.total_seconds() / 3600).astype(int).clip(0, N_HOURS - 1)
        merged["variable"] = merged["itemid"].map(LAB_ITEMS)
        rows.append(merged[["stay_id", "hour", "variable", "valuenum"]])

    if not rows:
        return pd.DataFrame(columns=["stay_id", "hour", "variable", "valuenum"])
    return pd.concat(rows, ignore_index=True)


def _build_tensor(base: pd.DataFrame, chart_long: pd.DataFrame, lab_long: pd.DataFrame) -> dict:
    """Assemble the (N, 48, 22) tensor by scattering long-form events into it (row-by-row)."""
    stay_ids = base["stay_id"].values
    stay_to_idx = {sid: i for i, sid in enumerate(stay_ids)}
    N = len(stay_ids)
    var_to_col = {v: i for i, v in enumerate(ALL_VARIABLES)}

    X = np.full((N, N_HOURS, N_VARS), np.nan, dtype=np.float32)

    # Age is static, so it's broadcast across every hour for each stay.
    age_col = var_to_col["age"]
    for _, row in base.iterrows():
        idx = stay_to_idx.get(row["stay_id"])
        if idx is not None:
            X[idx, :, age_col] = row["age"]

    # Scatter chart and lab readings into the tensor.
    for events_df in [chart_long, lab_long]:
        if events_df.empty:
            continue
        for _, row in tqdm(events_df.iterrows(), total=len(events_df), desc="filling tensor", disable=len(events_df) > 5_000_000):
            idx = stay_to_idx.get(row["stay_id"])
            col = var_to_col.get(row["variable"])
            if idx is None or col is None:
                continue
            hour = int(row["hour"])
            # When more than one reading lands in the same hour, take a running
            # mean — a cheap approximation that avoids a second pass.
            current = X[idx, hour, col]
            if np.isnan(current):
                X[idx, hour, col] = row["valuenum"]
            else:
                X[idx, hour, col] = (current + row["valuenum"]) / 2

    # Forward-fill per stay/variable, then zero-fill anything still missing
    # (typically the leading hours before the first reading).
    for i in range(N):
        for j in range(N_VARS):
            series = X[i, :, j]
            last_valid = np.nan
            for t in range(N_HOURS):
                if np.isnan(series[t]):
                    if not np.isnan(last_valid):
                        series[t] = last_valid
                else:
                    last_valid = series[t]
    X = np.nan_to_num(X, nan=0.0)

    return {
        "X": X,
        "y_mortality": base["y_mortality"].values.astype(np.int64),
        "y_sepsis": base["y_sepsis"].values.astype(np.int64),
        "stay_ids": stay_ids,
        "variable_names": ALL_VARIABLES,
    }


def _build_tensor_fast(base: pd.DataFrame, chart_long: pd.DataFrame, lab_long: pd.DataFrame) -> dict:
    """Vectorised counterpart to ``_build_tensor`` — same output, much faster."""
    stay_ids = base["stay_id"].values
    stay_to_idx = pd.Series(np.arange(len(stay_ids)), index=stay_ids)
    N = len(stay_ids)
    var_to_col = {v: i for i, v in enumerate(ALL_VARIABLES)}

    X = np.full((N, N_HOURS, N_VARS), np.nan, dtype=np.float32)

    # Broadcast static age across the time axis for every stay.
    age_col = var_to_col["age"]
    ages = base.set_index("stay_id")["age"].reindex(stay_ids).values.astype(np.float32)
    X[:, :, age_col] = ages[:, np.newaxis]

    # Collapse to one mean per (stay, hour, variable) cell via groupby.
    for events_df, label in [(chart_long, "chart"), (lab_long, "lab")]:
        if events_df.empty:
            continue
        events_df = events_df.copy()
        events_df["row_idx"] = events_df["stay_id"].map(stay_to_idx)
        events_df["col_idx"] = events_df["variable"].map(var_to_col)
        events_df = events_df.dropna(subset=["row_idx", "col_idx"])
        events_df["row_idx"] = events_df["row_idx"].astype(int)
        events_df["col_idx"] = events_df["col_idx"].astype(int)

        grouped = events_df.groupby(["row_idx", "hour", "col_idx"])["valuenum"].mean()
        for (ri, hr, ci), val in tqdm(grouped.items(), total=len(grouped), desc=f"fill {label}"):
            X[ri, hr, ci] = val

    # Forward-fill across time, vectorised per variable.
    print("Forward-filling NaN values...")
    for j in range(N_VARS):
        col = X[:, :, j]  # (N, 48)
        for t in range(1, N_HOURS):
            mask = np.isnan(col[:, t]) & ~np.isnan(col[:, t - 1])
            col[mask, t] = col[mask, t - 1]
        X[:, :, j] = col

    X = np.nan_to_num(X, nan=0.0)

    return {
        "X": X,
        "y_mortality": base["y_mortality"].values.astype(np.int64),
        "y_sepsis": base["y_sepsis"].values.astype(np.int64),
        "stay_ids": stay_ids,
        "variable_names": np.array(ALL_VARIABLES),
    }


def main():
    parser = argparse.ArgumentParser(description="Extract 48h time-series from MIMIC-IV")
    parser.add_argument("--mimic_root", default="../MIMIC-IV")
    parser.add_argument("--output", default="processed/mimic_iv_timeseries_48h.npz")
    parser.add_argument("--chunksize", type=int, default=2_000_000)
    args = parser.parse_args()

    mimic_root = Path(args.mimic_root)
    print("Loading base ICU stay info...")
    base = _build_base(mimic_root)
    print(f"  {len(base)} ICU stays")

    print("Extracting chartevents (first 48h)...")
    chart_long = _extract_chartevents(mimic_root / "icu" / "chartevents.csv.gz", base, args.chunksize)
    print(f"  {len(chart_long)} chart readings")

    print("Extracting labevents (first 48h)...")
    lab_long = _extract_labevents(mimic_root / "hosp" / "labevents.csv.gz", base, args.chunksize)
    print(f"  {len(lab_long)} lab readings")

    print("Building (N, 48, 22) tensor...")
    data = _build_tensor_fast(base, chart_long, lab_long)
    print(f"  X shape: {data['X'].shape}")
    print(f"  Mortality rate: {data['y_mortality'].mean():.3f}")
    print(f"  Sepsis rate: {data['y_sepsis'].mean():.3f}")

    # Quick sanity check: how many stays have any reading per variable.
    non_zero = (data["X"] != 0).any(axis=1).mean(axis=0)
    for i, v in enumerate(ALL_VARIABLES):
        print(f"    {v}: {non_zero[i]:.1%} of stays have data")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **data)
    print(f"Saved to {output} ({output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
