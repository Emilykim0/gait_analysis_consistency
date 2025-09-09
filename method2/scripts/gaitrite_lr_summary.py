#!/usr/bin/env python3
import csv
import os
import sys
from collections import defaultdict
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path

"""
Usage:
  python3 scripts/gaitrite_lr_summary.py \
      exports/GAITRite_202401xx_20250206/GAITRite.csv \
      exports/GAITRite_202401xx_20250206/FootFall.csv \
      exports/GAITRite_202401xx_20250206/Test.csv \
      exports/GAITRite_202401xx_20250206/summary_lr.csv

Notes:
- Matches FootFall rows to Test rows using (Gait_id, PassNo) and interval overlap
  between [StartPt, StopPt] (FootFall) and [X_Beg, X_End] (Test).
- Assigns side using Test.Foot (default map: 1=L, 2=R; override FOOT_MAP env as "1=L,2=R").
- Excludes acceleration/deceleration edges per pass: LR_EXCLUDE_EDGE env (default 1).
- Aggregates Presure0..15 per side: sums, means, ratios; computes region ratios via
  configs/presure_bin_mapping.csv if present, else default fore/mid/rear mapping.
"""

DEFAULT_GAITRITE = "exports/GAITRite_202401xx_20250206/GAITRite.csv"
DEFAULT_FOOTFALL = "exports/GAITRite_202401xx_20250206/FootFall.csv"
DEFAULT_TEST = "exports/GAITRite_202401xx_20250206/Test.csv"
DEFAULT_OUT = "exports/GAITRite_202401xx_20250206/summary_lr.csv"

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


def read_csv_dict(path: str) -> List[Dict[str, str]]:
    encodings = ["utf-8", "utf-8-sig", "cp1252", "latin1"]
    last_err = None
    for enc in encodings:
        try:
            with open(path, "r", newline="", encoding=enc, errors="strict") as f:
                return list(csv.DictReader(f))
        except Exception as e:
            last_err = e
            continue
    with open(path, "r", newline="", encoding="latin1", errors="replace") as f:
        return list(csv.DictReader(f))


def to_float(x: Optional[str]) -> Optional[float]:
    try:
        if x is None or x == "":
            return None
        return float(x)
    except Exception:
        return None


def overlap_len(a0: Optional[float], a1: Optional[float], b0: Optional[float], b1: Optional[float]) -> float:
    if a0 is None or a1 is None or b0 is None or b1 is None:
        return 0.0
    lo = max(a0, b0)
    hi = min(a1, b1)
    return max(0.0, hi - lo)


def parse_foot_map(env_val: Optional[str]) -> Dict[str, str]:
    """
    Resolve FOOT_MAP from env or configs/foot_map.env.
    Format: comma-separated like "0=L,1=R".
    Default remains empty (no mapping) unless provided.
    """
    m: Dict[str, str] = {}
    src = None
    if env_val:
        src = env_val
    else:
        cfg = Path("configs/foot_map.env")
        if cfg.exists():
            src = cfg.read_text(encoding="utf-8").strip()
    if not src:
        # as a last resort, assume GAITRite classic labels if present
        # (dataset uses 0/1; we avoid guessing here)
        return m
    try:
        parts = [p.strip() for p in src.split(",") if p.strip()]
        for p in parts:
            if "=" in p:
                k, v = [x.strip() for x in p.split("=", 1)]
                if k:
                    m[k] = v.upper()
        return m
    except Exception:
        return m


def match_footfalls(ff_rows: List[Dict[str, str]], test_rows: List[Dict[str, str]], exclude_edge_per_pass: int) -> List[Dict[str, Any]]:
    # index Test by (Gait_Id, PassNo) and also by Gait_Id (fallback)
    by_gp_tests: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    by_gid_tests: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for tr in test_rows:
        gid = tr.get("Gait_Id")
        pno = tr.get("PassNo")
        if not gid:
            continue
        tr2 = dict(tr)
        tr2["X_Beg_f"] = to_float(tr.get("X_Beg"))
        tr2["X_End_f"] = to_float(tr.get("X_End"))
        tr2["Foot_raw"] = (tr.get("Foot") or "").strip()
        by_gp_tests[(gid, pno)].append(tr2)
        by_gid_tests[gid].append(tr2)
    # sort
    for k in by_gp_tests:
        by_gp_tests[k].sort(key=lambda r: (r["X_Beg_f"] if r["X_Beg_f"] is not None else -1))
    for k in by_gid_tests:
        by_gid_tests[k].sort(key=lambda r: (r["X_Beg_f"] if r["X_Beg_f"] is not None else -1))

    # group FootFall by (Gait_id, PassNo) for edge exclusion
    by_gp_ff: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for fr in ff_rows:
        gid = fr.get("Gait_id")
        pno = fr.get("PassNo")
        if not gid:
            continue
        fr2 = dict(fr)
        fr2["StartPt_f"] = to_float(fr.get("StartPt"))
        fr2["StopPt_f"] = to_float(fr.get("StopPt"))
        by_gp_ff[(gid, pno)].append(fr2)

    matched: List[Dict[str, Any]] = []
    foot_map = parse_foot_map(os.getenv("FOOT_MAP"))

    # maintain consumption pointers for sequential fallback
    pos_by_gp: Dict[Tuple[str, str], int] = defaultdict(int)
    pos_by_gid: Dict[str, int] = defaultdict(int)

    for key, lst in by_gp_ff.items():
        gid, pno = key
        # sort by StartPt for edge exclusion
        lst.sort(key=lambda r: (r["StartPt_f"] if r["StartPt_f"] is not None else -1))
        if exclude_edge_per_pass and len(lst) > 2 * exclude_edge_per_pass:
            lst = lst[exclude_edge_per_pass: -exclude_edge_per_pass]
        tests = by_gp_tests.get(key) or []
        tests_fallback = by_gid_tests.get(gid) or []
        for fr in lst:
            best = None
            best_ov = -1.0
            # try overlap within same (gid,pass)
            for tr in tests:
                ov = overlap_len(fr["StartPt_f"], fr["StopPt_f"], tr["X_Beg_f"], tr["X_End_f"])
                if ov > best_ov:
                    best_ov = ov
                    best = tr
            # nearest X_Beg if overlap failed and we have StartPt
            if (best is None or best_ov <= 0) and tests and fr["StartPt_f"] is not None:
                def dist(tr):
                    return abs(fr["StartPt_f"] - tr["X_Beg_f"]) if tr["X_Beg_f"] is not None else float("inf")
                cand = min(tests, key=dist)
                if cand and dist(cand) != float("inf"):
                    best = cand
            # fallback: sequential consumption in (gid,pass) tests
            if best is None and tests:
                i = pos_by_gp[key]
                if i < len(tests):
                    best = tests[i]
                    pos_by_gp[key] = i + 1
            # last resort: use gid-level tests sequentially
            if best is None and tests_fallback:
                j = pos_by_gid[gid]
                if j < len(tests_fallback):
                    best = tests_fallback[j]
                    pos_by_gid[gid] = j + 1
            side = None
            if best is not None:
                foot_raw = best.get("Foot_raw")
                side = foot_map.get(foot_raw)
            m = dict(fr)
            m["Side"] = side or ""
            matched.append(m)
    return matched


def load_region_map(path: str = "configs/presure_bin_mapping.csv") -> Dict[int, str]:
    regions = {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            rdr = csv.DictReader(f)
            for r in rdr:
                b = int(r["bin"])  # type: ignore
                regions[b] = r["region"].strip()
    except FileNotFoundError:
        # default mapping
        for b in range(16):
            if b <= 5:
                regions[b] = "forefoot"
            elif b <= 10:
                regions[b] = "midfoot"
            else:
                regions[b] = "rearfoot"
    return regions


def aggregate_by_side(matched_ff: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    # key: (Gait_id, Side) aggregated; also keep per Gait_id totals
    agg: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in matched_ff:
        gid = r.get("Gait_id")
        side = r.get("Side") or ""
        if not gid or side == "":
            # skip unmatched side
            continue
        key = (gid, side)
        a = agg.get(key)
        if a is None:
            a = {
                "n": 0,
                "bin_sum": [0.0]*16,
                "total_sum": 0.0,
            }
            agg[key] = a
        a["n"] += 1
        row_sum = 0.0
        for i, col in enumerate(PRESURE_COLS):
            v = to_float(r.get(col)) or 0.0
            a["bin_sum"][i] += v
            row_sum += v
        a["total_sum"] += row_sum

    # finalize
    for key, a in agg.items():
        n = a["n"] or 1
        total = a["total_sum"]
        a["bin_mean"] = [x / n for x in a["bin_sum"]]
        a["total_mean"] = total / n
        a["bin_ratio"] = [ (x / total) if total > 0 else 0.0 for x in a["bin_sum"] ]
    return agg


def write_summary_lr(gait_rows: List[Dict[str, str]], agg_side: Dict[Tuple[str, str], Dict[str, Any]], out_csv: str) -> None:
    # map gait rows by id
    gait_by_id = {r.get("id"): r for r in gait_rows if r.get("id")}

    regions = load_region_map()
    region_bins: Dict[str, List[int]] = defaultdict(list)
    for b, reg in regions.items():
        region_bins[reg].append(b)
    region_names = sorted(region_bins.keys())

    # header
    header = []
    header.extend([c for c in GAITRITE_KEEP if gait_rows and c in gait_rows[0].keys()])
    header += [
        "n_footfalls_L", "n_footfalls_R",
        "presure_total_sum_L", "presure_total_sum_R",
        "presure_total_mean_L", "presure_total_mean_R",
    ]
    # per-side bin ratios (optional heavy)
    header += [f"presure_bin_ratio_L_{i}" for i in range(16)]
    header += [f"presure_bin_ratio_R_{i}" for i in range(16)]
    # region ratios per side
    for reg in region_names:
        header += [f"ratio_{reg}_L", f"ratio_{reg}_R"]

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        # iterate over all gait ids that have either side
        gait_ids = set(k[0] for k in agg_side.keys())
        for gid in sorted(gait_ids, key=lambda x: (int(x) if str(x).isdigit() else 1e18, x)):
            gait = gait_by_id.get(gid)
            if not gait:
                continue
            L = agg_side.get((gid, "L"))
            R = agg_side.get((gid, "R"))
            row = []
            for c in GAITRITE_KEEP:
                if gait and c in gait:
                    row.append(gait[c])
            row.append(L["n"] if L else 0)
            row.append(R["n"] if R else 0)
            row.append(f"{(L['total_sum'] if L else 0.0):.6f}")
            row.append(f"{(R['total_sum'] if R else 0.0):.6f}")
            row.append(f"{(L['total_mean'] if L else 0.0):.6f}")
            row.append(f"{(R['total_mean'] if R else 0.0):.6f}")
            # bin ratios
            for i in range(16):
                v = L['bin_ratio'][i] if L else 0.0
                row.append(f"{v:.6f}")
            for i in range(16):
                v = R['bin_ratio'][i] if R else 0.0
                row.append(f"{v:.6f}")
            # region ratios
            def sum_region(a, reg):
                if not a:
                    return 0.0
                bins = region_bins[reg]
                s = sum(a['bin_sum'][i] for i in bins)
                tot = a['total_sum']
                return (s / tot) if tot > 0 else 0.0
            for reg in region_names:
                row.append(f"{sum_region(L, reg):.6f}")
                row.append(f"{sum_region(R, reg):.600f}".replace(".600", ".6"))
            w.writerow(row)


def main():
    gaitrite_csv = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_GAITRITE
    footfall_csv = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_FOOTFALL
    test_csv = sys.argv[3] if len(sys.argv) > 3 else DEFAULT_TEST
    out_csv = sys.argv[4] if len(sys.argv) > 4 else DEFAULT_OUT

    gait_rows = read_csv_dict(gaitrite_csv)
    ff_rows = read_csv_dict(footfall_csv)
    test_rows = read_csv_dict(test_csv)

    excl = int(os.getenv("LR_EXCLUDE_EDGE", "1"))

    matched = match_footfalls(ff_rows, test_rows, exclude_edge_per_pass=excl)
    agg_side = aggregate_by_side(matched)

    write_summary_lr(gait_rows, agg_side, out_csv)
    print(f"Wrote LR summary: {out_csv}")


if __name__ == "__main__":
    main()

