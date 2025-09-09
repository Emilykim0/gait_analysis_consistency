#!/usr/bin/env python3
import subprocess
from pathlib import Path

SRC_DIR = Path(".")                # 현재 mdb 폴더 안에서 실행한다고 가정
EXPORTS = SRC_DIR / "exports"
TABLES = ["GAITRite", "FootFall", "Test", "XYtable"]

EXPORTS.mkdir(exist_ok=True)

for mdb in SRC_DIR.glob("*.mdb"):
    base = mdb.stem   # 확장자 제거 이름
    outdir = EXPORTS / base
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"=== {mdb.name} → {outdir} ===")

    # 테이블 목록 찍어보기
    subprocess.run(["mdb-tables", "-1", str(mdb)])

    for T in TABLES:
        out_csv = outdir / f"{T}.csv"
        try:
            # 선임님처럼 직접 CSV로 추출 (blob 포함)
            with open(out_csv, "w") as f:
                res = subprocess.run(
                    ["mdb-export", "-D", "%Y-%m-%d %H:%M:%S", str(mdb), T],
                    stdout=f, stderr=subprocess.PIPE, text=True
                )
            if res.returncode == 0:
                print(f" - {T}: saved ({out_csv})")
            else:
                print(f" - {T}: not found/skipped")
                out_csv.unlink(missing_ok=True)
        except Exception as e:
            print(f" - {T}: error {e}")
