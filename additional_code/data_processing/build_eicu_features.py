#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm


SEPSIS_ICD9 = ("99591", "99592", "78552")
SEPSIS_ICD10_PREFIX = ("A40", "A41", "R6520", "R6521")
SEPSIS_TEXT_TERMS = ("sepsis", "septic shock", "severe sepsis")

EICU_VITAL_COLS = [
    "temperature",
    "sao2",
    "heartrate",
    "respiration",
    "cvp",
    "etco2",
    "systemicsystolic",
    "systemicdiastolic",
    "systemicmean",
    "pasystolic",
    "padiastolic",
    "pamean",
    "st1",
    "st2",
    "st3",
    "icp",
]

EICU_LAB_NAMES = [
    "albumin",
    "anion gap",
    "BUN",
    "bicarbonate",
    "calcium",
    "chloride",
    "creatinine",
    "glucose",
    "Hct",
    "Hgb",
    "lactate",
    "magnesium",
    "paCO2",
    "paO2",
    "pH",
    "platelets x 1000",
    "potassium",
    "PT - INR",
    "sodium",
    "WBC x 1000",
]


def _read_csv(path: Path, usecols=None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, usecols=usecols, low_memory=False)


def _clean_age(age: object) -> float:
    text = str(age).strip()
    if text == "> 89":
        return 90.0
    return pd.to_numeric(text, errors="coerce")


def _contains_sepsis_text(value: object) -> bool:
    text = str(value).lower()
    return any(term in text for term in SEPSIS_TEXT_TERMS)


def _contains_sepsis_icd(value: object) -> bool:
    text = str(value)
    codes = [c.strip().replace(".", "").upper() for c in text.split(",")]
    for code in codes:
        if code in SEPSIS_ICD9 or any(code.startswith(prefix) for prefix in SEPSIS_ICD10_PREFIX):
            return True
    return False


def _safe_feature_name(value: object, prefix: str, max_len: int = 48) -> str:
    text = str(value).lower().strip()
    text = "".join(ch if ch.isalnum() else "_" for ch in text)
    text = "_".join(part for part in text.split("_") if part)
    return f"{prefix}_{text[:max_len]}" if text else f"{prefix}_missing"


def _cap_categories(df: pd.DataFrame, columns: list[str], top_k: int) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        if col not in out.columns:
            continue
        values = out[col].fillna("MISSING").astype(str)
        if top_k > 0:
            top = set(values.value_counts().head(top_k).index)
            values = values.where(values.isin(top), "OTHER")
        out[col] = values
    return out


def _add_diagnosis_features(base: pd.DataFrame, diagnosis_path: Path, admission_dx_path: Path, top_diag_terms: int) -> pd.DataFrame:
    dx = _read_csv(
        diagnosis_path,
        usecols=["patientunitstayid", "diagnosisoffset", "diagnosisstring", "icd9code", "diagnosispriority"],
    )
    dx["diagnosisstring"] = dx["diagnosisstring"].fillna("")
    dx["icd9code"] = dx["icd9code"].fillna("")
    dx["diag_term"] = dx["diagnosisstring"].str.split("|").str[-1].str.lower().str.strip()
    dx["diag_is_sepsis"] = [
        _contains_sepsis_text(s) or _contains_sepsis_icd(c) for s, c in zip(dx["diagnosisstring"], dx["icd9code"])
    ]
    dx_48 = dx[(pd.to_numeric(dx["diagnosisoffset"], errors="coerce") <= 2880) | dx["diagnosisoffset"].isna()]
    sepsis = dx_48.groupby("patientunitstayid")["diag_is_sepsis"].max().astype(int).rename("dx_sepsis").reset_index()
    counts = dx.groupby("patientunitstayid").size().rename("diag_count").reset_index()
    primary = (
        dx.sort_values(["patientunitstayid", "diagnosispriority", "diagnosisoffset"], na_position="last")
        .groupby("patientunitstayid")["diag_term"]
        .first()
        .rename("primary_diag_term")
        .reset_index()
    )
    out = base.merge(sepsis, on="patientunitstayid", how="left").merge(counts, on="patientunitstayid", how="left").merge(primary, on="patientunitstayid", how="left")
    out["dx_sepsis"] = out["dx_sepsis"].fillna(0).astype(int)
    out["diag_count"] = out["diag_count"].fillna(0).astype(float)

    adm_dx = _read_csv(admission_dx_path, usecols=["patientunitstayid", "admitdxname", "admitdxpath", "admitdxtext"])
    adm_dx["admitdxname"] = adm_dx["admitdxname"].fillna("")
    adm_dx["admitdxpath"] = adm_dx["admitdxpath"].fillna("")
    adm_dx["admitdxtext"] = adm_dx["admitdxtext"].fillna("")
    adm_dx["admit_sepsis"] = [
        _contains_sepsis_text(" ".join(vals)) for vals in zip(adm_dx["admitdxname"], adm_dx["admitdxpath"], adm_dx["admitdxtext"])
    ]
    admit_sepsis = adm_dx.groupby("patientunitstayid")["admit_sepsis"].max().astype(int).rename("admit_sepsis").reset_index()
    out = out.merge(admit_sepsis, on="patientunitstayid", how="left")
    out["admit_sepsis"] = out["admit_sepsis"].fillna(0).astype(int)
    out["y_sepsis"] = ((out["dx_sepsis"] == 1) | (out["admit_sepsis"] == 1) | out["apacheadmissiondx"].map(_contains_sepsis_text)).astype(int)

    if top_diag_terms > 0:
        top = dx["diag_term"].value_counts().head(top_diag_terms).index
        small = dx[dx["diag_term"].isin(top)].drop_duplicates(["patientunitstayid", "diag_term"])
        mat = pd.crosstab(small["patientunitstayid"], small["diag_term"]).clip(upper=1)
        mat.columns = [_safe_feature_name(c, "diag") for c in mat.columns]
        out = out.merge(mat.reset_index(), on="patientunitstayid", how="left")
    return out


def _add_apache_features(base: pd.DataFrame, apache_path: Path) -> pd.DataFrame:
    cols = [
        "patientunitstayid",
        "acutephysiologyscore",
        "apachescore",
        "predictedicumortality",
        "predictediculos",
        "predictedhospitalmortality",
        "predictedhospitallos",
        "actualventdays",
        "predventdays",
    ]
    ap = _read_csv(apache_path, usecols=cols)
    for col in cols:
        if col != "patientunitstayid":
            ap[col] = pd.to_numeric(ap[col], errors="coerce")
    ap = ap.groupby("patientunitstayid", as_index=False).mean(numeric_only=True)
    return base.merge(ap, on="patientunitstayid", how="left")


def _aggregate_vitals(root: Path, chunksize: int) -> pd.DataFrame:
    path = root / "vitalPeriodic.csv.gz"
    chunks = pd.read_csv(
        path,
        usecols=["patientunitstayid", "observationoffset", *EICU_VITAL_COLS],
        chunksize=chunksize,
        low_memory=False,
    )
    rows = []
    for chunk in tqdm(chunks, desc="aggregating eICU vitalPeriodic"):
        chunk = chunk[pd.to_numeric(chunk["observationoffset"], errors="coerce").between(0, 2880)]
        if chunk.empty:
            continue
        for col in EICU_VITAL_COLS:
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
        agg = chunk.groupby("patientunitstayid")[EICU_VITAL_COLS].agg(["mean", "std", "min", "max", "count"])
        agg.columns = [f"vital_{name}_{stat}" for name, stat in agg.columns]
        rows.append(agg.reset_index())
    if not rows:
        return pd.DataFrame(columns=["patientunitstayid"])
    out = pd.concat(rows, ignore_index=True)
    return out.groupby("patientunitstayid", as_index=False).mean(numeric_only=True)


def _aggregate_labs(root: Path, chunksize: int) -> pd.DataFrame:
    path = root / "lab.csv.gz"
    lab_names = set(EICU_LAB_NAMES)
    chunks = pd.read_csv(
        path,
        usecols=["patientunitstayid", "labresultoffset", "labname", "labresult"],
        chunksize=chunksize,
        low_memory=False,
    )
    rows = []
    for chunk in tqdm(chunks, desc="aggregating eICU lab"):
        chunk = chunk[pd.to_numeric(chunk["labresultoffset"], errors="coerce").between(0, 2880)]
        chunk = chunk[chunk["labname"].isin(lab_names)]
        if chunk.empty:
            continue
        chunk["labresult"] = pd.to_numeric(chunk["labresult"], errors="coerce")
        chunk = chunk.dropna(subset=["labresult"])
        agg = chunk.groupby(["patientunitstayid", "labname"])["labresult"].agg(["mean", "std", "min", "max", "count"]).reset_index()
        rows.append(agg)
    if not rows:
        return pd.DataFrame(columns=["patientunitstayid"])
    all_labs = pd.concat(rows, ignore_index=True)
    all_labs = all_labs.groupby(["patientunitstayid", "labname"]).agg({"mean": "mean", "std": "mean", "min": "min", "max": "max", "count": "sum"}).reset_index()
    wide = all_labs.pivot(index="patientunitstayid", columns="labname")
    wide.columns = [f"lab_{_safe_feature_name(name, '', max_len=32).strip('_')}_{stat}" for stat, name in wide.columns]
    return wide.reset_index()


def build_features(args: argparse.Namespace) -> Path:
    root = Path(args.eicu_root)
    patient = _read_csv(root / "patient.csv.gz")
    hospital = _read_csv(root / "hospital.csv.gz")
    df = patient.merge(hospital, on="hospitalid", how="left")
    df["stay_id"] = df["patientunitstayid"]
    df["patient_id"] = df["patienthealthsystemstayid"]
    df["hospital_id"] = df["hospitalid"]
    df["age_numeric"] = df["age"].map(_clean_age)
    df["admissionheight"] = pd.to_numeric(df["admissionheight"], errors="coerce")
    df["admissionweight"] = pd.to_numeric(df["admissionweight"], errors="coerce")
    df["dischargeweight"] = pd.to_numeric(df["dischargeweight"], errors="coerce")
    df["unit_los_hours"] = pd.to_numeric(df["unitdischargeoffset"], errors="coerce") / 60.0
    df["hospital_los_hours"] = pd.to_numeric(df["hospitaldischargeoffset"], errors="coerce") / 60.0
    df["hospital_admit_offset_hours"] = pd.to_numeric(df["hospitaladmitoffset"], errors="coerce") / 60.0
    df["y_mortality"] = df["hospitaldischargestatus"].astype(str).str.lower().eq("expired").astype(int)
    df = _add_apache_features(df, root / "apachePatientResult.csv.gz")
    df = _add_diagnosis_features(df, root / "diagnosis.csv.gz", root / "admissionDx.csv.gz", args.top_diag_terms)
    if args.include_events:
        df = df.merge(_aggregate_vitals(root, args.chunksize), on="patientunitstayid", how="left")
        df = df.merge(_aggregate_labs(root, args.chunksize), on="patientunitstayid", how="left")

    categorical = [
        "gender",
        "ethnicity",
        "apacheadmissiondx",
        "hospitaladmitsource",
        "hospitaldischargelocation",
        "unittype",
        "unitadmitsource",
        "unitstaytype",
        "unitdischargelocation",
        "numbedscategory",
        "teachingstatus",
        "region",
        "primary_diag_term",
    ]
    keep = [
        "patient_id",
        "stay_id",
        "hospital_id",
        "y_mortality",
        "y_sepsis",
        "age_numeric",
        "admissionheight",
        "admissionweight",
        "dischargeweight",
        "unit_los_hours",
        "hospital_los_hours",
        "hospital_admit_offset_hours",
        "diag_count",
        "acutephysiologyscore",
        "apachescore",
        "predictedicumortality",
        "predictediculos",
        "predictedhospitalmortality",
        "predictedhospitallos",
        "actualventdays",
        "predventdays",
    ]
    keep_set = set(keep)
    numeric_extra = [
        c
        for c in df.columns
        if c not in keep_set
        and (c.startswith("diag_") or c.startswith("vital_") or c.startswith("lab_"))
    ]
    out = df[keep + categorical + numeric_extra].copy()
    out = _cap_categories(out, categorical, args.top_categorical_values)
    out = pd.get_dummies(out, columns=[c for c in categorical if c in out.columns], dummy_na=True, dtype=int)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output, index=False)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Build processed eICU tabular features for CI-FL experiments.")
    parser.add_argument("--eicu_root", default="../eicu-crd/2.0", help="Path containing eICU CSV.GZ tables.")
    parser.add_argument("--output", default="processed/eicu_ci_fl_features.csv")
    parser.add_argument("--top_diag_terms", type=int, default=100)
    parser.add_argument("--top_categorical_values", type=int, default=50)
    parser.add_argument("--include_events", action="store_true", help="Aggregate first-48h vitalPeriodic and lab features. Slower but closer to the draft.")
    parser.add_argument("--chunksize", type=int, default=1_000_000)
    args = parser.parse_args()
    output = build_features(args)
    print(f"Wrote {output}")
    print("Labels: y_mortality=hospitaldischargestatus == Expired; y_sepsis=diagnosis/admission/APACHE sepsis text or ICD-coded sepsis.")
    if not args.include_events:
        print("Note: --include_events was not set, so first-48h vital/lab aggregates were skipped.")


if __name__ == "__main__":
    main()
