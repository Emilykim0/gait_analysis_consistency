#!/usr/bin/env python3
import csv
import os
import sys
from collections import defaultdict
from typing import List, Dict, Any, Tuple, Optional

from gaitrite_lr_summary import read_csv_dict, to_float, match_footfalls

"""
Usage:
  python3 scripts/gaitrite_lr_verify.py \
      exports/GAITRite_202401xx_20250206/FootFall.csv \
      exports/GAITRite_202401xx_20250206/Test.csv \
      exports/GAITRite_202401xx_20250206/lr_verify_sample.csv \
      --gait-ids 1,2,3 --per-pass 10

This script materializes per-footfall rows with assigned Side, for a subset of Gait_id and
first N per PassNo, to help manual verification (video/clinical notes matching).
"""

DEFAULT_FOOTFALL = "exports/GAITRite_202401xx_20250206/FootFall.csv"
DEFAULT_TEST = "exports/GAITRite_202401xx_20250206/Test.csv"
DEFAULT_OUT = "exports/GAITRite_202401xx_20250206/lr_verify_sample.csv"


def parse_args(argv: List[str]) -> Tuple[str, str, str, List[str], int]:
    footfall_csv = DEFAULT_FOOTFALL
    test_csv = DEFAULT_TEST
    out_csv = DEFAULT_OUT
    gait_ids: List[str] = []
    per_pass = 10
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == '--gait-ids':
            i += 1
            gait_ids = argv[i].split(',')
        elif a == '--per-pass':
            i += 1
            per_pass = int(argv[i])
        elif a.endswith('.csv'):
            # positional override
            if footfall_csv == DEFAULT_FOOTFALL:
                footfall_csv = a
            elif test_csv == DEFAULT_TEST:
                test_csv = a
            else:
                out_csv = a
        i += 1
    return footfall_csv, test_csv, out_csv, gait_ids, per_pass


def main():
    footfall_csv, test_csv, out_csv, gait_ids, per_pass = parse_args(sys.argv[1:])
    ff_rows = read_csv_dict(footfall_csv)
    test_rows = read_csv_dict(test_csv)

    excl = int(os.getenv('LR_EXCLUDE_EDGE', '0'))
    matched = match_footfalls(ff_rows, test_rows, exclude_edge_per_pass=excl)

    # filter by gait_ids if provided and limit per pass
    by_key: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in matched:
        gid = r.get('Gait_id')
        pno = r.get('PassNo')
        if gait_ids and gid not in gait_ids:
            continue
        by_key[(gid, pno)].append(r)

    for k in by_key:
        by_key[k].sort(key=lambda r: (to_float(r.get('StartPt')) or -1))
        if per_pass and len(by_key[k]) > per_pass:
            by_key[k] = by_key[k][:per_pass]

    # write compact verify CSV
    cols = [
        'Gait_id','PT_id','PassNo','Side','StartPt','StopPt'
    ] + [f'Presure{i}' for i in range(16)]

    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for (gid, pno), lst in sorted(by_key.items()):
            for r in lst:
                row = [r.get('Gait_id'), r.get('PT_id'), r.get('PassNo'), r.get('Side'), r.get('StartPt'), r.get('StopPt')]
                row += [r.get(f'Presure{i}', '') for i in range(16)]
                w.writerow(row)

    print(f"Wrote LR verify sample: {out_csv}")


if __name__ == '__main__':
    main()

