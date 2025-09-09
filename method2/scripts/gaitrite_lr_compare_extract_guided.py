#!/usr/bin/env python3
import csv
import sys
from pathlib import Path

"""
Guided difference extractor focusing on presumptive asymmetries:
- If mapA shows larger rearfoot ratio on 'R' while mapB on 'L', flag sign_flip_rearfoot.
- Output top N cases to help choosing FOOT_MAP.
Usage:
  python3 scripts/gaitrite_lr_compare_extract_guided.py exports/GAITRite_202401xx_20250206 \
      exports/GAITRite_202401xx_20250206/lr_compare_guided.csv 50
"""

def read_csv(path: Path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))

def to_f(x):
    try:
        return float(x)
    except:
        return 0.0


def main():
    if len(sys.argv) < 3:
        print("Usage: python3 scripts/gaitrite_lr_compare_extract_guided.py <exports_dir> <out_csv> [topN]")
        sys.exit(1)
    base = Path(sys.argv[1])
    out_csv = Path(sys.argv[2])
    topN = int(sys.argv[3]) if len(sys.argv) > 3 else 50

    A = read_csv(base / 'summary_lr_mapA.csv')
    B = read_csv(base / 'summary_lr_mapB.csv')
    if not A or not B:
        print('missing input summaries')
        sys.exit(1)
    regs = []
    for h in A[0].keys():
        if h.startswith('ratio_') and h.endswith('_L'):
            regs.append(h[len('ratio_'):-len('_L')])
    regs = sorted(set(regs))

    out = []
    b_by_id = {r.get('id'): r for r in B if r.get('id')}
    for a in A:
        gid = a.get('id')
        if not gid or gid not in b_by_id:
            continue
        b = b_by_id[gid]
        rec = {'id': gid, 'Velocity': a.get('Velocity', '')}
        score = 0.0
        for reg in regs:
            aL = to_f(a.get(f'ratio_{reg}_L'))
            aR = to_f(a.get(f'ratio_{reg}_R'))
            bL = to_f(b.get(f'ratio_{reg}_L'))
            bR = to_f(b.get(f'ratio_{reg}_R'))
            diffA = aL - aR
            diffB = bL - bR
            rec[f'diff_{reg}_A'] = f"{diffA:.6f}"
            rec[f'diff_{reg}_B'] = f"{diffB:.6f}"
            flip = diffA * diffB < 0
            rec[f'sign_flip_{reg}'] = 'Y' if flip else 'N'
            score += abs(diffA) + abs(diffB)
        rec['score'] = f"{score:.6f}"
        out.append(rec)

    out.sort(key=lambda r: float(r['score']), reverse=True)
    fields = ['id','Velocity'] + sum([[f'diff_{reg}_A', f'diff_{reg}_B', f'sign_flip_{reg}'] for reg in regs], []) + ['score']
    with out_csv.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in out[:topN]:
            w.writerow(r)
    print(f"Wrote guided differences: {out_csv}")


if __name__ == '__main__':
    main()

