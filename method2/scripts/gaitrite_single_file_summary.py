#!/usr/bin/env python3
import csv
import os
import sys
from collections import defaultdict

"""
Usage:
  python3 scripts/gaitrite_single_file_summary.py \
      exports/GAITRite_202401xx_20250206/GAITRite.csv \
      exports/GAITRite_202401xx_20250206/FootFall.csv \
      exports/GAITRite_202401xx_20250206/summary.csv
If no args provided, defaults to the above paths.

This script:
- Loads GAITRite (trial-level spatiotemporal metrics)
- Loads FootFall (pressure bin summaries per footfall)
- Aggregates FootFall per Gait_id (sum, mean, ratio for Presure0..15)
- Joins on GAITRite.id == FootFall.Gait_id
- Writes a compact summary CSV
"""

DEFAULT_GAITRITE = "exports/GAITRite_202401xx_20250206/GAITRite.csv"
DEFAULT_FOOTFALL = "exports/GAITRite_202401xx_20250206/FootFall.csv"
DEFAULT_OUT = "exports/GAITRite_202401xx_20250206/summary.csv"

# GAITRite columns to keep in summary if present
GAITRITE_KEEP = [
    "id", "Pt_id", "TestSetId", "Time", "Distance", "Amb_Time", "Velocity",
    "Step_Count", "Cadence",
    "Step_Time_L", "Step_Time_R",
    "Stride_Len_L", "Stride_Len_R",
    "Supp_Base_L", "Supp_Base_R",
    "Swing_Perc_L", "Swing_Perc_R",
    "Stance_Perc_L", "Stance_Perc_R",
    "S_supp_Perc_L", "S_supp_Perc_R",
    "D_Supp_PercL", "D_Supp_PercR",
    "ToeInOutL", "ToeInOutR",
    "FAP",
]

PRESURE_COLS = [f"Presure{i}" for i in range(16)]


def read_csv_dict(path):
    # try utf-8, then fall back to latin1 to tolerate binary-ish Blob columns
    encodings = ["utf-8", "utf-8-sig", "cp1252", "latin1"]
    last_err = None
    for enc in encodings:
        try:
            with open(path, "r", newline="", encoding=enc, errors="strict") as f:
                return list(csv.DictReader(f))
        except Exception as e:
            last_err = e
            continue
    # final fallback: open with latin1 and replace errors
    with open(path, "r", newline="", encoding="latin1", errors="replace") as f:
        return list(csv.DictReader(f))


def to_float(x):
    try:
        if x is None or x == "":
            return None
        return float(x)
    except Exception:
        return None


def aggregate_footfall(rows, exclude_edge_per_pass: int = 0):
    """
    Aggregate FootFall per Gait_id.
    If exclude_edge_per_pass > 0, drop the first/last N footfalls per (Gait_id, PassNo)
    sorted by StartPt to approximate excluding acceleration/deceleration steps.
    """
    # group by (Gait_id, PassNo)
    by_gp = defaultdict(list)
    for r in rows:
        gid = r.get("Gait_id")
        pno = r.get("PassNo")
        if not gid:
            continue
        by_gp[(gid, pno)].append(r)

    # optionally drop edges
    kept = []
    for (gid, pno), lst in by_gp.items():
        # sort by StartPt if available
        def sp(x):
            v = to_float(x.get("StartPt"))
            return v if v is not None else -1
        lst_sorted = sorted(lst, key=sp)
        if exclude_edge_per_pass and len(lst_sorted) > 2 * exclude_edge_per_pass:
            lst_sorted = lst_sorted[exclude_edge_per_pass: -exclude_edge_per_pass]
        kept.extend(lst_sorted)

    # aggregate across kept rows into Gait_id
    agg = {}
    for r in kept:
        gid = r.get("Gait_id")
        a = agg.get(gid)
        if a is None:
            a = {
                "n_footfalls": 0,
                "presure_bin_sum": [0.0]*16,
                "presure_total_sum": 0.0,
            }
            agg[gid] = a
        a["n_footfalls"] += 1
        row_sum = 0.0
        for i, col in enumerate(PRESURE_COLS):
            v = to_float(r.get(col)) or 0.0
            a["presure_bin_sum"][i] += v
            row_sum += v
        a["presure_total_sum"] += row_sum

    # finalize computed metrics
    for gid, a in agg.items():
        n = a["n_footfalls"] or 1
        total = a["presure_total_sum"]
        a["presure_bin_mean"] = [x / n for x in a["presure_bin_sum"]]
        a["presure_total_mean"] = total / n
        if total > 0:
            a["presure_bin_ratio"] = [x / total for x in a["presure_bin_sum"]]
        else:
            a["presure_bin_ratio"] = [0.0]*16
    return agg


def main():
    gaitrite_csv = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_GAITRITE
    footfall_csv = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_FOOTFALL
    out_csv = sys.argv[3] if len(sys.argv) > 3 else DEFAULT_OUT

    # load GAITRite
    gait_rows = read_csv_dict(gaitrite_csv)
    # map by id
    gait_by_id = {r.get("id"): r for r in gait_rows if r.get("id")}

    # load FootFall
    ff_rows = read_csv_dict(footfall_csv)
    # exclude first/last N footfalls per pass to remove accel/decel (config via env or default 1)
    excl = int(os.getenv("GAIT_EXCLUDE_EDGE", "1"))
    ff_agg = aggregate_footfall(ff_rows, exclude_edge_per_pass=excl)

    # prepare header
    header = []
    # keep GAITRite columns if present
    header.extend([c for c in GAITRITE_KEEP if c in gait_rows[0].keys()])
    # add pressure aggregate columns
    header += ["n_footfalls", "presure_total_sum", "presure_total_mean"]
    header += [f"presure_bin_sum_{i}" for i in range(16)]
    header += [f"presure_bin_mean_{i}" for i in range(16)]
    header += [f"presure_bin_ratio_{i}" for i in range(16)]

    # write joined rows for GAITRite ids that have FootFall aggregate
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for gid, a in ff_agg.items():
            gait = gait_by_id.get(gid)
            if not gait:
                continue
            row = []
            for c in GAITRITE_KEEP:
                if c in gait:
                    row.append(gait[c])
            row += [
                a["n_footfalls"],
                f"{a['presure_total_sum']:.6f}",
                f"{a['presure_total_mean']:.6f}",
            ]
            row += [f"{x:.6f}" for x in a["presure_bin_sum"]]
            row += [f"{x:.6f}" for x in a["presure_bin_mean"]]
            row += [f"{x:.6f}" for x in a["presure_bin_ratio"]]
            w.writerow(row)

    print(f"Wrote summary: {out_csv}")


if __name__ == "__main__":
    main()

