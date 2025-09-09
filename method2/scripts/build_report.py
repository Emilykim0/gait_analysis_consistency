#!/usr/bin/env python3
import os
import sys
import csv
from pathlib import Path
import json

"""
Generate a simple HTML report from summary.csv and summary_lr.csv.
Usage:
  python3 scripts/build_report.py exports/GAITRite_202401xx_20250206 report.html
"""

def html_escape(s: str) -> str:
    return (
        s.replace("&", "&amp;")
         .replace("<", "&lt;")
         .replace(">", "&gt;")
    )


def table_preview_csv(path: Path, max_rows=10, max_cols=12) -> str:
    if not path.exists():
        return f"<p>Missing: {path}</p>"
    rows = []
    with open(path, newline='', encoding='utf-8') as f:
        rdr = csv.reader(f)
        for i, row in enumerate(rdr):
            rows.append(row)
            if i >= max_rows:
                break
    if not rows:
        return f"<p>Empty: {path}</p>"
    head = rows[0][:max_cols]
    body = rows[1:][:max_rows]
    html = ["<table border='1' cellspacing='0' cellpadding='4'>"]
    html.append("<thead><tr>" + "".join(f"<th>{html_escape(c)}</th>" for c in head) + "</tr></thead>")
    html.append("<tbody>")
    for r in body:
        html.append("<tr>" + "".join(f"<td>{html_escape(c)}</td>" for c in r[:max_cols]) + "</tr>")
    html.append("</tbody></table>")
    return "\n".join(html)


def main():
    if len(sys.argv) < 3:
        print("Usage: python3 scripts/build_report.py <exports_dir> <out_html>")
        sys.exit(1)
    exports_dir = Path(sys.argv[1])
    out_html = Path(sys.argv[2])

    summary = exports_dir / 'summary.csv'
    summary_lr = exports_dir / 'summary_lr.csv'
    mapA = exports_dir / 'summary_lr_mapA.csv'
    mapB = exports_dir / 'summary_lr_mapB.csv'

    # Try reading a small slice of summary_lr for plotting
    js_data = []
    try:
        import pandas as pd
        df = pd.read_csv(summary_lr)
        # keep small subset to avoid huge HTML
        keep_cols = [c for c in df.columns if c.startswith('ratio_') or c in ['id','Velocity']]
        js_data = df[keep_cols].head(100).to_dict(orient='records')
    except Exception:
        js_data = []

    parts = [
        "<html><head><meta charset='utf-8'><title>GAITRite Report</title>",
        "<script src='https://cdn.plot.ly/plotly-2.27.0.min.js'></script>",
        "</head><body>",
        f"<h1>GAITRite Report: {html_escape(str(exports_dir))}</h1>",
        "<h2>Summary (Gait-level, accel/decel excluded)</h2>",
        table_preview_csv(summary),
        "<h2>Summary L/R</h2>",
        table_preview_csv(summary_lr),
        "<h2>FOOT_MAP Comparison</h2>",
        table_preview_csv(mapA),
        table_preview_csv(mapB),
        "<h2>L/R Region Ratios (Plotly)</h2>",
        "<div id='plot_forefoot'></div>",
        "<div id='plot_midfoot'></div>",
        "<div id='plot_rearfoot'></div>",
        f"<script>const DATA={json.dumps(js_data)};\n" \
        "function plotRatio(divId, reg){\n" \
        "  const x=DATA.map(r=>r.id);\n" \
        "  const yL=DATA.map(r=>r['ratio_'+reg+'_L']);\n" \
        "  const yR=DATA.map(r=>r['ratio_'+reg+'_R']);\n" \
        "  const trL={x, y:yL, type:'bar', name:'L'};\n" \
        "  const trR={x, y:yR, type:'bar', name:'R'};\n" \
        "  Plotly.newPlot(divId, [trL, trR], {title: reg+' ratio (top100)'}, {responsive:true});\n" \
        "}\n" \
        "plotRatio('plot_forefoot','forefoot');\n" \
        "plotRatio('plot_midfoot','midfoot');\n" \
        "plotRatio('plot_rearfoot','rearfoot');\n" \
        "</script>",
        "</body></html>",
    ]

    out_html.write_text("\n".join(parts), encoding='utf-8')
    print(f"Wrote report: {out_html}")


if __name__ == '__main__':
    main()

