# gait_analysis_consistency

> 💡 본 프로젝트는 **영상 + velocity**만으로 신뢰도 높은 보행 지표를 산출하기 위해  
> ① velocity–feature **참조표(reference)**를 만드는 **방법1**,  
> ② DL이 **초기 측정값만 예측**하고 **공식 계산**으로 최종 지표를 얻는 **방법2**를 정리·비교한 저장소입니다.  
> 원본 데이터는 비공개로 유지하며, **코드/설정/결과 이미지(PNG)**만 버전 관리합니다.

---

## 🎯 목표
- 딥러닝 모델의 **예측값 일관성**(consistency) 보조
- GAITRite 지표 체계에 대한 **대체/보완 전략** 수립
- 재현 가능한 파이프라인과 **시각화 결과(PNG)** 공유

---

## 📦 저장소 구성
```
gait_analysis_consistency/
├─ method1/                           # Velocity–feature 관계/모델 (회사 DL 데이터 기반)
│  ├─ Velocity_Relationship/
│  │  ├─ outputs_automl/              # (자동 생성) AutoML 결과
│  │  ├─ outputs_corr/                # (자동 생성) 상관/통계 결과
│  │  ├─ velocity_automl.py
│  │  └─ velocity_stats_and_corr.py
│  ├─ Velocity_Stride_Swing/
│  │  ├─ interactive_3d_visualization.py
│  │  ├─ scalar_velocity_analysis.py
│  │  └─ zone_velocity_models.py
│  └─ gaitrite_full_dataset.csv       # 데이터는 기본적으로 커밋 금지
│
├─ method2/                           # GAITRite 전체 지표 기반(초기→공식→최종)
│  ├─ analysis/
│  │  ├─ gait_symmetry_analysis.py
│  │  ├─ gait_velocity_stats_table.py
│  │  └─ gait_velocity_stats_visual.py
│  ├─ configs/
│  │  ├─ foot_map.env
│  │  └─ presure_bin_mapping.csv      # (오탈자 그대로) 커밋 금지
│  ├─ exports/
│  │  └─ README.md
│  ├─ results/
│  │  ├─ symmetry/
│  │  └─ velocity_stats/
│  ├─ scripts/
│  │  ├─ build_report.py
│  │  ├─ gaitrite_lr_compare_extract_guided.py
│  │  ├─ gaitrite_lr_compare_extract.py
│  │  ├─ gaitrite_lr_compare_maps.py
│  │  ├─ gaitrite_lr_summary.py
│  │  ├─ gaitrite_lr_verify.py
│  │  └─ gaitrite_single_file_summary.py
│  └─ src/
│     ├─ combine_datasets.py
│     └─ export_mdb_to_csv.py
│
├─ .gitignore
├─ requirements.txt
└─ README.md
```

> ⚠️ **데이터 비공개 원칙**  
> `*.mdb`, `*.csv`, `*.npy`, `*.mp4` 등은 **커밋하지 않습니다**.  
> `method2/exports/`는 경로만 유지하고 파일은 업로드하지 않습니다.

---

## 🧪 빠른 실행 개요

### 방법1 (velocity–feature 관계/모델)
```bash
# 통계/상관
python method1/Velocity_Relationship/velocity_stats_and_corr.py \
  --in <your_company_train_csv> \
  --out method1/Velocity_Relationship/outputs_corr

# AutoML (옵션)
python method1/Velocity_Relationship/velocity_automl.py \
  --in <your_company_train_csv> \
  --out method1/Velocity_Relationship/outputs_automl

# Stride/Swing 분석
python method1/Velocity_Stride_Swing/scalar_velocity_analysis.py \
  --in <your_company_train_csv> \
  --out method1/Velocity_Stride_Swing

python method1/Velocity_Stride_Swing/zone_velocity_models.py \
  --in <your_company_train_csv> \
  --out method1/Velocity_Stride_Swing
```


### 방법2 (GAITRite 초기→공식→최종)
```bash
# MDB → CSV
python method2/scripts/export_mdb_to_csv.py --mdb /path/to/GAITRite.mdb --out method2/exports/sessionX/

# 병합/검증
python method2/scripts/combine_datasets.py       --in method2/exports/sessionX --out method2/exports/sessionX
python method2/scripts/gaitrite_lr_verify.py     --in method2/exports/sessionX --out method2/exports/sessionX

# 분석/시각화 (PNG는 method2/results/로 저장)
python method2/analysis/gait_velocity_stats.py   --in method2/exports/sessionX --out method2/results/velocity_stats
python method2/analysis/symmetry_analysis.py     --in method2/exports/sessionX --out method2/results/symmetry
```

### 📜 라이선스/보안
- 사내 연구·포트폴리오 공개 범위 내 코드/이미지만 포함
- 데이터 파일 일체는 커밋 금지
---