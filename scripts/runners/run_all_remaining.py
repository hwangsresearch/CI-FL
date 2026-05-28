"""
Run ALL remaining experiments sequentially:
1. Multi-seed + Top-K + Cache analysis + N=6 analysis (reinforcement)
2. FedPAQ quantization baseline
3. Sepsis supplement (K sensitivity + Scalability)
4. 100-round long-term convergence
"""

import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = [
    ("Multi-seed + Top-K + Cache + N=6", "scripts/run_reinforcement_experiments.py"),
    ("FedPAQ quantization baseline", "scripts/run_fedpaq_experiments.py"),
    ("Sepsis K + Scalability supplement", "scripts/run_sepsis_supplement.py"),
    ("100-round convergence", "scripts/run_100rounds_experiment.py"),
]


def main():
    start_all = time.time()

    for i, (name, script) in enumerate(SCRIPTS, 1):
        print(f"\n{'#'*70}")
        print(f"# [{i}/{len(SCRIPTS)}] {name}")
        print(f"# Script: {script}")
        print(f"{'#'*70}\n")
        sys.stdout.flush()

        t0 = time.time()
        result = subprocess.run(
            [sys.executable, "-u", script],
            cwd=str(Path(__file__).parent.parent),
        )
        elapsed = (time.time() - t0) / 3600

        if result.returncode != 0:
            print(f"\n*** ERROR: {name} failed with return code {result.returncode} ***")
            print(f"*** Continuing to next experiment... ***\n")
        else:
            print(f"\n*** {name} completed in {elapsed:.1f} hours ***\n")

    total = (time.time() - start_all) / 3600
    print(f"\n{'='*70}")
    print(f"ALL EXPERIMENTS COMPLETED in {total:.1f} hours")
    print(f"{'='*70}")
    print(f"\nResult files:")
    print(f"  - results/reinforcement_results.json")
    print(f"  - results/fedpaq_results.json")
    print(f"  - results/sepsis_supplement_results.json")
    print(f"  - results/100rounds_results.json")


if __name__ == "__main__":
    main()
