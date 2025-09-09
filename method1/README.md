# Method 1 — Velocity–Feature 관계 분석

> 우리 회사 **DL 학습 데이터**에서 velocity와 예측 지표(25개)의 관계를 정리하여  
> **참조표(reference)**를 만들고, 모델 예측의 **일관성 보조**에 활용합니다.

---

## 📂 폴더 구조
```
method1/
├─ Velocity_Relationship/
│ ├─ outputs_automl/ # (자동 생성) AutoML 결과물
│ ├─ outputs_corr/ # (자동 생성) 상관/통계 결과물
│ ├─ velocity_automl.py # velocity↔feature 간 단순 모델/AutoML
│ └─ velocity_stats_and_corr.py # 분포/상관/Top-R² 산점도+추세선
├─ Velocity_Stride_Swing/
│ ├─ interactive_3d_visualization.py # 3D 산점(velocity-stride-swing)
│ ├─ scalar_velocity_analysis.py # 전구간 다항식 및 구간(46/100) 분석
│ └─ zone_velocity_models.py # 구간별 비선형식(최적 R² 기준)
└─ gaitrite_full_dataset.csv # ⚠️ 데이터 커밋 금지(로컬 테스트용)
```

> ⚠️ **데이터 비공개 원칙**: `*.csv`는 `.gitignore` 대상입니다.  
> 로컬 테스트 파일은 커밋하지 말아주세요.

---

## 🔧 실행 예시

### 1. Velocity–Feature 통계/상관
```bash
python method1/Velocity_Relationship/velocity_stats_and_corr.py \
  --in <your_company_train_csv> \
  --exclude_meta True \
  --out method1/Velocity_Relationship/outputs_corr
```
산출: velocity 히스토그램, 상관 히트맵(범주형/메타 제외), Top-R² 산점도+추세선(PNG)


### 2. 간단 모델/AutoML
```bash
python method1/Velocity_Relationship/velocity_automl.py \
  --in <your_company_train_csv> \
  --out method1/Velocity_Relationship/outputs_automl \
  --models linear lasso ridge poly2 poly3 log
```
산출: 모델별 R²/MAE, 최고 성능 모델 메모


### 3. Stride–Swing 관계(구간 분석 포함)
```bash
# 전구간/구간별(저<46, 중46–100, 고>100) 다항식 적합
python method1/Velocity_Stride_Swing/scalar_velocity_analysis.py \
  --in <your_company_train_csv> \
  --zones 46 100 \
  --out method1/Velocity_Stride_Swing

# 구간별 비선형(최적 R²) 시도
python method1/Velocity_Stride_Swing/zone_velocity_models.py \
  --in <your_company_train_csv> \
  --zones 46 100 \
  --candidates poly2 poly3 exp spline \
  --out method1/Velocity_Stride_Swing

# 3D 시각화
python method1/Velocity_Stride_Swing/interactive_3d_visualization.py \
  --in <your_company_train_csv> \
  --out method1/Velocity_Stride_Swing
```

---

### 🧭 해석 가이드(요약)
- 전구간 다항식: R² ≈ 0.8로 나쁘지 않으나, 구간 분리(저/중/고) 시 성능 급락(특히 고속) → 3차식 선택에도 미흡
- 3D 분포가 “면”이 아닌 길쭉한 타원형 → velocity 단일 변수로는 한계