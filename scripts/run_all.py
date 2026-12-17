"""Reproduce the study and its plots and interactive demo from the repository root."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2, help="Concurrent CPU training processes")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = Path(__file__).resolve().parents[1]
    steps = [
        ["-m", "unittest", "discover", "-s", "tests", "-v"],
        ["-m", "solubility_audit.experiment", "--workers", str(args.workers)],
        ["-m", "solubility_audit.analysis", "results"],
        ["scripts/verify_results.py"],
        ["scripts/influence.py"],
        ["scripts/figures.py"],
        ["scripts/build_explorer.py"],
    ]
    for step in steps:
        print("Running", *step, flush=True)
        subprocess.run([sys.executable, *step], cwd=root, check=True)
    print("Complete. See results/primary.json and demo/Solubility_Audit_Demo.html.")


if __name__ == "__main__":
    main()
