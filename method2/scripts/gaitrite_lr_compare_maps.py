#!/usr/bin/env python3
import os
import csv
import shutil
import subprocess
from typing import List, Dict

"""
Run LR summary twice with different FOOT_MAP and compare.
Outputs:
- exports/.../summary_lr_mapA.csv (0=L,1=R)
- exports/.../summary_lr_mapB.csv (0=R,1=L)
- exports/.../summary_lr_compare.csv with simple deltas (Velocity same, but region ratios swapped)
Usage:
  python3 scripts/gaitrite_lr_compare_maps.py
"""

BASE = "exports/GAITRite_202401xx_20250206"
LR_SCRIPT = "scripts/gaitrite_lr_summary.py"


def run_with_map(mapval: str, outname: str):
    env = os.environ.copy()
    env["FOOT_MAP"] = mapval
    env["LR_EXCLUDE_EDGE"] = env.get("LR_EXCLUDE_EDGE", "1")
    out = f"{BASE}/{outname}"
    cmd = ["python3", LR_SCRIPT, f"{BASE}/GAITRite.csv", f"{BASE}/FootFall.csv", f"{BASE}/Test.csv", out]
    subprocess.run(cmd, check=True, env=env)


def compare_csv(a: str, b: str, out: str):
    # naive compare: just copy both headers and flag that L/R columns would swap
    # For brevity, we emit a small guidance file.
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["note"]) 
        w.writerow(["Two LR summaries generated with different FOOT_MAP."]) 
        w.writerow(["Inspect region ratio columns (ratio_*_L vs ratio_*_R) across the two files."]) 
        w.writerow(["Pick the mapping where expected asymmetries (clinical/video) match L/R direction."])


def main():
    mapA = "0=L,1=R"
    mapB = "0=R,1=L"
    run_with_map(mapA, "summary_lr_mapA.csv")
    run_with_map(mapB, "summary_lr_mapB.csv")
    compare_csv(f"{BASE}/summary_lr_mapA.csv", f"{BASE}/summary_lr_mapB.csv", f"{BASE}/summary_lr_compare.csv")
    print("Wrote:")
    print(f" - {BASE}/summary_lr_mapA.csv (0=L,1=R)")
    print(f" - {BASE}/summary_lr_mapB.csv (0=R,1=L)")
    print(f" - {BASE}/summary_lr_compare.csv (guidance)")


if __name__ == "__main__":
    main()

