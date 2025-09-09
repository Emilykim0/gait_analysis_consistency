# Method 2 — GAITRite 초기값 예측 → 공식 계산으로 최종 지표 산출

> DL은 **초기 측정값(발 좌표, 접촉 이벤트, 시간 등)**만 예측하고,  
> **지표 간 수식 관계**로 중간/최종 지표(25개)를 계산하는 접근입니다.  
> 데이터는 GAITRite 전체 지표를 포함(원본 비공개).

---

## 📂 폴더 구조
```
method2/
├─ analysis/ # 통계/관계/대칭성 분석 스크립트
├─ configs/
│ ├─ foot_map.env
│ └─ presure_bin_mapping.csv # (오탈자 개선: pressure_... 권장)
├─ exports/ # (비어있음) 데이터 산출 경로 — README.md 포함
├─ results/ # PNG 결과물만 보관
│ ├─ symmetry/
│ └─ velocity_stats/
├─ scripts/ # MDB→CSV, 병합, 검증, 요약 등
└─ src/ # (선택) 공용 유틸/모듈
```

---

## 🔧 실행 파이프라인

### 1. MDB → CSV
```bash
python method2/scripts/export_mdb_to_csv.py \
  --mdb /path/to/GAITRite.mdb \
  --out method2/exports/sessionX/
```

### 2. 병합/요약/검증
```bash
python method2/scripts/combine_datasets.py   --in method2/exports/sessionX --out method2/exports/sessionX
python method2/scripts/gaitrite_lr_verify.py --in method2/exports/sessionX --out method2/exports/sessionX
```

### 3. 분석/시각화
```bash
# Velocity 통계/관계
python method2/analysis/gait_velocity_stats.py \
  --in method2/exports/sessionX \
  --out method2/results/velocity_stats

# 좌우 균형 분석
python method2/analysis/symmetry_analysis.py \
  --in method2/exports/sessionX \
  --out method2/results/symmetry
```

>📌 결과물은 **PNG만 method2/results/**에 저장됩니다. CSV/HTML은 exports/에 생성되지만 커밋 금지.

---

## 📊 좌우 균형 분석(요약)
- 산점도(L vs R) + y=x 대칭선, |L−R| 분포(평균±SD), **L/R 비율(1 이탈)**로 비대칭성 평가
- 전반 상관: Cycle Time/Support Base는 거의 완벽 대칭(r≈0.99), Swing%·Step Time·Double Support%는 중간 수준(r≈0.7)
- 속도 그룹별: 저속군은 Swing%·Double Support% 차이가 더 큼 → 속도↑일수록 균형 회복 경향
- 해석: Velocity는 균형 지표의 핵심 조절 변수, 방법2의 공식 기반 산출과 궁합 우수

---

## 🔧 설정/매핑
- configs/foot_map.env : Test.Foot 코드→L/R 매핑(예: 0=L,1=R)
- configs/presure_bin_mapping.csv : Presure0..15 → fore/mid/rearfoot 매핑
- 임시 기준: 0–5=forefoot, 6–10=midfoot, 11–15=rearfoot
- 속도 구간: 저속 <46, 중속 46–100, 고속 >100 (cm/s)

---

## 🔐 보안
- method2/exports/의 CSV 등은 외부 반출 금지
- 저장소에는 **결과 이미지(PNG)**만 커밋

---
