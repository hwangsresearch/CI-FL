"""
Run ALL additional experiments sequentially:
1. LoRA rank sensitivity (r=2,4,8,16)
2. CI-FL + FedPAQ hybrid
3. Cache component ablation
4. tau sensitivity on eICU
5. Extra seeds (789, 1000) for 5-seed extension
6. Client dropout robustness
"""

import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = [
    ("LoRA rank sensitivity", "scripts/run_lora_rank_sensitivity.py"),
    ("CI-FL + FedPAQ hybrid", "scripts/run_cifl_fedpaq_hybrid.py"),
    ("Cache component ablation", "scripts/run_cache_ablation.py"),
    ("tau sensitivity on eICU", "scripts/run_tau_sensitivity_eicu.py"),
    ("Extra seeds (789, 1000)", "scripts/run_extra_seeds.py"),
    ("Client dropout robustness", "scripts/run_client_dropout.py"),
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
    print(f"ALL ADDITIONAL EXPERIMENTS COMPLETED in {total:.1f} hours")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
