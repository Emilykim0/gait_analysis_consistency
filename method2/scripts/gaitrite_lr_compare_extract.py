#!/usr/bin/env python3
import csv
import sys
from pathlib import Path

"""
Extract key differences between two FOOT_MAP LR summaries to aid map selection.
Usage:
  python3 scripts/gaitrite_lr_compare_extract.py exports/GAITRite_202401xx_20250206 \
      exports/GAITRite_202401xx_20250206/lr_compare_top_differences.csv
Assumes the two input files exist:
  - <base>/summary_lr_mapA.csv  (FOOT_MAP=0=L,1=R)
  - <base>/summary_lr_mapB.csv  (FOOT_MAP=0=R,1=L)
"""

def read_csv(path: Path):
    with path.open(newline='', encoding='utf-8') as f:
        rdr = csv.DictReader(f)
        rows = list(rdr)
    return rows


def to_float(x):
    try:
        return float(x)
    except Exception:
        return None


def main():
    if len(sys.argv) < 3:
        print("Usage: python3 scripts/gaitrite_lr_compare_extract.py <exports_dir> <out_csv>")
        sys.exit(1)
    base = Path(sys.argv[1])
    out_csv = Path(sys.argv[2])

    a = read_csv(base / 'summary_lr_mapA.csv')
    b = read_csv(base / 'summary_lr_mapB.csv')

    # index by id
    a_by_id = {r.get('id'): r for r in a if r.get('id')}
    b_by_id = {r.get('id'): r for r in b if r.get('id')}

    # discover region names from headers
    headers = a[0].keys() if a else []
    regions = []
    for h in headers:
        if h.startswith('ratio_') and h.endswith('_L'):
            reg = h[len('ratio_'):-len('_L')]
            regions.append(reg)
    regions = sorted(set(regions))

    out_rows = []
    for gid, ra in a_by_id.items():
        rb = b_by_id.get(gid)
        if not rb:
            continue
        # capture velocity as context if present
        vel = ra.get('Velocity')
        # compute per-region diffs
        row = {
            'id': gid,
            'Velocity': vel or '',
        }
        max_abs = 0.0
        for reg in regions:
            aL = to_float(ra.get(f'ratio_{reg}_L')) or 0.0
            aR = to_float(ra.get(f'ratio_{reg}_R')) or 0.0
            bL = to_float(rb.get(f'ratio_{reg}_L')) or 0.0
            bR = to_float(rb.get(f'ratio_{reg}_R')) or 0.0
            diffA = aL - aR
            diffB = bL - bR
            row[f'diff_{reg}_A'] = f"{diffA:.6f}"
            row[f'diff_{reg}_B'] = f"{diffB:.6f}"
            row[f'sign_flip_{reg}'] = 'Y' if diffA * diffB < 0 else 'N'
            max_abs = max(max_abs, abs(diffA), abs(diffB))
        # include total pressure side diff (mapA)
        sL = to_float(ra.get('presure_total_sum_L')) or 0.0
        sR = to_float(ra.get('presure_total_sum_R')) or 0.0
        row['sum_diff_A'] = f"{(sL - sR):.6f}"
        row['max_abs_diff'] = f"{max_abs:.6f}"
        out_rows.append(row)

    # sort by max_abs_diff descending
    out_rows.sort(key=lambda r: float(r['max_abs_diff']), reverse=True)

    # header
    out_headers = ['id','Velocity']
    for reg in regions:
        out_headers += [f'diff_{reg}_A', f'diff_{reg}_B', f'sign_flip_{reg}']
    out_headers += ['sum_diff_A','max_abs_diff']

    with out_csv.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=out_headers)
        w.writeheader()
        for r in out_rows[:50]:  # top 50
            w.writerow(r)

    print(f"Wrote top differences: {out_csv}")


if __name__ == '__main__':
    main()

