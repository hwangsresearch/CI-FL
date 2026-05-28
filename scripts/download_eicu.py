"""
Download eICU-CRD v2.0 from PhysioNet.

Requirements:
- PhysioNet credentialed access (same credentials as MIMIC-IV)
- wget installed, or use Python requests

Usage:
    python scripts/download_eicu.py --user YOUR_PHYSIONET_USERNAME

The script will prompt for your password.
Data will be saved to data/eicu/
"""

import os
import sys
import subprocess
from pathlib import Path
import getpass


EICU_FILES = [
    "patient.csv.gz",
    "vitalPeriodic.csv.gz",
    "vitalAperiodic.csv.gz",
    "lab.csv.gz",
    "diagnosis.csv.gz",
]

BASE_URL = "https://physionet.org/files/eicu-crd/2.0"


def download_with_wget(username, password, out_dir):
    """Download using wget (most reliable for PhysioNet)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for fname in EICU_FILES:
        url = f"{BASE_URL}/{fname}"
        out_path = out_dir / fname

        if out_path.exists():
            print(f"  Already exists: {fname}, skipping")
            continue

        print(f"  Downloading: {fname}...")
        cmd = [
            "wget", "-N", "-c",
            "--user", username,
            "--password", password,
            "-P", str(out_dir),
            url,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  ERROR downloading {fname}: {result.stderr[:200]}")
        else:
            print(f"  Done: {fname}")


def download_with_requests(username, password, out_dir):
    """Fallback: download using Python requests."""
    import requests

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.auth = (username, password)

    for fname in EICU_FILES:
        url = f"{BASE_URL}/{fname}"
        out_path = out_dir / fname

        if out_path.exists():
            print(f"  Already exists: {fname}, skipping")
            continue

        print(f"  Downloading: {fname}...")
        resp = session.get(url, stream=True)
        if resp.status_code != 200:
            print(f"  ERROR {resp.status_code}: {resp.reason}")
            continue

        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        with open(out_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = downloaded / total * 100
                    print(f"\r    {pct:.1f}% ({downloaded // (1024*1024)}MB)", end="")
        print(f"\n  Done: {fname}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Download eICU-CRD from PhysioNet")
    parser.add_argument("--user", required=True, help="PhysioNet username")
    parser.add_argument("--out-dir", default="data/eicu", help="Output directory")
    parser.add_argument("--method", choices=["wget", "requests"], default="wget",
                        help="Download method")
    args = parser.parse_args()

    password = getpass.getpass("PhysioNet password: ")

    print(f"\nDownloading eICU-CRD v2.0 to {args.out_dir}/")
    print(f"Files: {EICU_FILES}\n")

    if args.method == "wget":
        download_with_wget(args.user, password, args.out_dir)
    else:
        download_with_requests(args.user, password, args.out_dir)

    print("\nDownload complete!")
    print(f"Next step: python scripts/preprocess_eicu.py")


if __name__ == "__main__":
    main()
