"""Rebuild the empirical tables and figures from separately supplied research inputs."""
from pathlib import Path
import argparse
import hashlib
import os
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--corpus", type=Path)
    args = ap.parse_args()
    if not (args.data/"pairs.csv").is_file():
        ap.error("Supply the data directory from the matching replication package.")
    if args.out.exists():
        ap.error("Choose a fresh output directory.")
    if args.corpus:
        with args.corpus.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest() != "ea9a4b14c3a7ab5216091433883c2476484d7cc251f63cefa926998be93d091e":
                ap.error("Unexpected corpus archive.")
    args.out.mkdir(parents=True)
    env = dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg",
               WEIGHTS_DATA=str(args.data.resolve()))
    def run(script, *extra):
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve().parent/"code"/script),
                        "--out", str(args.out.resolve()), *extra], env=env, check=True)
    if args.corpus:
        run("00_rebuild_texts.py", "--corpus", str(args.corpus.resolve()))
    for script in ["01_theory_checks.py","02_analysis.py","03_figures.py"]:
        run(script)


if __name__ == "__main__":
    main()
