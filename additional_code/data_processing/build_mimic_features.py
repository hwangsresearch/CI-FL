#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


SEPSIS_ICD9 = ("99591", "99592", "78552")
SEPSIS_ICD10_PREFIX = ("A40", "A41", "R6520", "R6521")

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


def _read_csv(path: Path, usecols=None, parse_dates=None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, usecols=usecols, parse_dates=parse_dates, low_memory=False)


def _sepsis_label(icd_code: object, icd_version: object) -> bool:
    code = str(icd_code).replace(".", "").upper()
    try:
        version = int(icd_version)
    except Exception:
        version = 0
    if version == 9:
        return code in SEPSIS_ICD9
    if version == 10:
        return any(code.startswith(prefix) for prefix in SEPSIS_ICD10_PREFIX)
    return code in SEPSIS_ICD9 or any(code.startswith(prefix) for prefix in SEPSIS_ICD10_PREFIX)


def _add_diagnosis_features(base: pd.DataFrame, diagnoses_path: Path, top_diag_prefixes: int) -> pd.DataFrame:
    dx = _read_csv(diagnoses_path, usecols=["hadm_id", "seq_num", "icd_code", "icd_version"])
    dx["icd_code"] = dx["icd_code"].astype(str).str.replace(".", "", regex=False).str.upper()
    dx["diag_prefix"] = dx["icd_code"].str[:3]
    sepsis = dx.assign(_sepsis=[_sepsis_label(c, v) for c, v in zip(dx["icd_code"], dx["icd_version"])])
    sepsis = sepsis.groupby("hadm_id")["_sepsis"].max().astype(int).rename("y_sepsis").reset_index()
    counts = dx.groupby("hadm_id").size().rename("diag_count").reset_index()
    first_dx = (
        dx.sort_values(["hadm_id", "seq_num"])
        .groupby("hadm_id")["diag_prefix"]
        .first()
        .rename("primary_diag_prefix")
        .reset_index()
    )
    out = base.merge(sepsis, on="hadm_id", how="left").merge(counts, on="hadm_id", how="left").merge(first_dx, on="hadm_id", how="left")
    out["y_sepsis"] = out["y_sepsis"].fillna(0).astype(int)
    out["diag_count"] = out["diag_count"].fillna(0).astype(float)
    if top_diag_prefixes > 0:
        top = dx["diag_prefix"].value_counts().head(top_diag_prefixes).index
        small = dx[dx["diag_prefix"].isin(top)].drop_duplicates(["hadm_id", "diag_prefix"])
        mat = pd.crosstab(small["hadm_id"], small["diag_prefix"]).clip(upper=1)
        mat.columns = [f"diag_{c}" for c in mat.columns]
        out = out.merge(mat.reset_index(), on="hadm_id", how="left")
    return out


def _aggregate_first48(
    table_path: Path,
    stays: pd.DataFrame,
    id_col: str,
    time_col: str,
    value_col: str,
    item_map: dict[int, str],
    chunksize: int,
) -> pd.DataFrame:
    stay_windows = stays[["stay_id", "hadm_id", "intime", "outtime"]].copy()
    stay_windows["end48"] = stay_windows["intime"] + pd.Timedelta(hours=48)
    stay_windows["window_end"] = stay_windows[["outtime", "end48"]].min(axis=1)
    key = "stay_id" if id_col == "stay_id" else "hadm_id"
    windows = stay_windows[[key, "intime", "window_end"]].drop_duplicates(key)
    itemids = set(item_map)
    chunks = pd.read_csv(
        table_path,
        usecols=[id_col, "itemid", time_col, value_col],
        parse_dates=[time_col],
        chunksize=chunksize,
        low_memory=False,
    )
    rows = []
    for chunk in tqdm(chunks, desc=f"aggregating {table_path.name}"):
        chunk = chunk[chunk["itemid"].isin(itemids)]
        if chunk.empty:
            continue
        chunk[value_col] = pd.to_numeric(chunk[value_col], errors="coerce")
        chunk = chunk.dropna(subset=[value_col])
        merged = chunk.merge(windows, left_on=id_col, right_on=key, how="inner")
        merged = merged[(merged[time_col] >= merged["intime"]) & (merged[time_col] <= merged["window_end"])]
        if merged.empty:
            continue
        merged["name"] = merged["itemid"].map(item_map)
        agg = merged.groupby([key, "name"])[value_col].agg(["mean", "std", "min", "max", "count"]).reset_index()
        rows.append(agg)
    if not rows:
        return pd.DataFrame({key: windows[key]})
    agg_all = pd.concat(rows, ignore_index=True)
    agg_all = agg_all.groupby([key, "name"]).agg({"mean": "mean", "std": "mean", "min": "min", "max": "max", "count": "sum"}).reset_index()
    wide = agg_all.pivot(index=key, columns="name")
    wide.columns = [f"{name}_{stat}" for stat, name in wide.columns]
    return wide.reset_index()


def build_features(args: argparse.Namespace) -> Path:
    root = Path(args.mimic_root)
    icu = root / "icu"
    hosp = root / "hosp"
    stays = _read_csv(icu / "icustays.csv.gz", parse_dates=["intime", "outtime"])
    admissions = _read_csv(
        hosp / "admissions.csv.gz",
        usecols=[
            "subject_id",
            "hadm_id",
            "admittime",
            "dischtime",
            "deathtime",
            "admission_type",
            "admission_location",
            "insurance",
            "language",
            "marital_status",
            "race",
            "edregtime",
            "edouttime",
            "hospital_expire_flag",
        ],
        parse_dates=["admittime", "dischtime", "deathtime", "edregtime", "edouttime"],
    )
    patients = _read_csv(hosp / "patients.csv.gz", usecols=["subject_id", "gender", "anchor_age"])
    df = stays.merge(admissions, on=["subject_id", "hadm_id"], how="inner").merge(patients, on="subject_id", how="left")
    df["y_mortality"] = df["hospital_expire_flag"].astype(int)
    df["icu_los_hours"] = df["los"].astype(float) * 24.0
    df["ed_los_hours"] = (df["edouttime"] - df["edregtime"]).dt.total_seconds() / 3600.0
    df["age"] = pd.to_numeric(df["anchor_age"], errors="coerce")
    df = _add_diagnosis_features(df, hosp / "diagnoses_icd.csv.gz", args.top_diag_prefixes)
    if args.include_events:
        chartevents = _aggregate_first48(
            icu / "chartevents.csv.gz",
            df[["stay_id", "hadm_id", "intime", "outtime"]],
            "stay_id",
            "charttime",
            "valuenum",
            CHARTEVENT_ITEMS,
            args.chunksize,
        )
        df = df.merge(chartevents, on="stay_id", how="left")
        labevents = _aggregate_first48(
            hosp / "labevents.csv.gz",
            df[["stay_id", "hadm_id", "intime", "outtime"]],
            "hadm_id",
            "charttime",
            "valuenum",
            LAB_ITEMS,
            args.chunksize,
        )
        df = df.merge(labevents, on="hadm_id", how="left")
    categorical = [
        "gender",
        "admission_type",
        "admission_location",
        "insurance",
        "language",
        "marital_status",
        "race",
        "first_careunit",
        "last_careunit",
        "primary_diag_prefix",
    ]
    keep = [
        "subject_id",
        "hadm_id",
        "stay_id",
        "y_mortality",
        "y_sepsis",
        "age",
        "icu_los_hours",
        "ed_los_hours",
        "diag_count",
    ]
    keep_set = set(keep)
    numeric_extra = [
        c
        for c in df.columns
        if c not in keep_set
        and (c.startswith("diag_") or any(c.startswith(prefix + "_") for prefix in set(CHARTEVENT_ITEMS.values()) | set(LAB_ITEMS.values())))
    ]
    out = df[keep + categorical + numeric_extra].copy()
    out = pd.get_dummies(out, columns=[c for c in categorical if c in out.columns], dummy_na=True, dtype=int)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output, index=False)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Build processed MIMIC-IV tabular features for CI-FL experiments.")
    parser.add_argument("--mimic_root", default="../MIMIC-IV", help="Path containing hosp/ and icu/ directories.")
    parser.add_argument("--output", default="processed/mimic_iv_ci_fl_features.csv")
    parser.add_argument("--top_diag_prefixes", type=int, default=100)
    parser.add_argument("--include_events", action="store_true", help="Aggregate selected first-48h chartevents and labevents. Slower but closer to the draft.")
    parser.add_argument("--chunksize", type=int, default=1_000_000)
    args = parser.parse_args()
    output = build_features(args)
    print(f"Wrote {output}")
    print("Labels: y_mortality=hospital_expire_flag; y_sepsis=ICD-coded sepsis during admission.")
    if not args.include_events:
        print("Note: --include_events was not set, so first-48h vital/lab aggregates were skipped.")


if __name__ == "__main__":
    main()
