# exports/ — 데이터 산출물(비공개)

이 디렉토리는 로컬 실행 시 생성되는 **중간/최종 CSV·HTML**을 저장하는 **작업 경로**입니다.  
보안/용량 이슈로 **Git 커밋 대상이 아니며**, 경로만 유지합니다.

---

## 📂 생성 파일(예시)

### 원본(MDB → CSV)
- `GAITRite.csv` : 트라이얼(패스) 단위 요약 지표
- `FootFall.csv` : 발자국 단위 `Presure0..15` 합계
- `Test.csv` : 스텝/이벤트 좌표·시간
- `XYtable.csv` : ROI/레이아웃 메타(없을 수 있음)

### 파생 CSV
- `summary.csv` : 트라이얼 단위 압력 집계(가속/감속 제외 규칙 반영)
- `summary_lr.csv` : 좌/우 분리 집계 + BIN 비율(`presure_bin_ratio_L/R_*`)
- `summary_lr_mapA.csv`, `summary_lr_mapB.csv` : FOOT_MAP 가정 2안 비교
- `lr_verify_sample.csv` : 좌/우 매칭 검증용 샘플
- `lr_compare_top_differences.csv`, `lr_compare_guided.csv` : 매핑 비교 지원

---

## ⚙️ 생성 방법(요약)

```bash
# MDB → CSV
python method2/scripts/export_mdb_to_csv.py --mdb /path/to/GAITRite.mdb --out method2/exports/sessionX/

# 병합/요약/검증
python method2/scripts/combine_datasets.py       --in method2/exports/sessionX --out method2/exports/sessionX
python method2/scripts/gaitrite_lr_verify.py     --in method2/exports/sessionX --out method2/exports/sessionX

# 분석 산출(결과 PNG는 method2/results/ 로 저장)
python method2/analysis/gait_velocity_stats.py   --in method2/exports/sessionX --out method2/results/velocity_stats
python method2/analysis/symmetry_analysis.py     --in method2/exports/sessionX --out method2/results/symmetry
```
---

## 🔐 거버넌스
- 환자/피험자 식별 가능 정보는 사내 규정에 따라 처리
- 본 디렉토리 파일은 Git 업로드 금지, 사내 스토리지(NAS/S3)에서 관리

---