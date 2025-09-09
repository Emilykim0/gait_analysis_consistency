# -*- coding: utf-8 -*-
"""
Velocity AutoML & Visualization (Full)
- Train/Valid/Test split: test_vids.txt 기준으로 Test 고정, 나머지에서 Train/Valid 분리
- 모든 피처×모델 조합 성능 계산(CSV 저장) + 히트맵(R2/MAE) + 산점도
- 산점도 빨간선 = '데이터 추세형' 자동선택(Linear/Poly2/Poly3/Log1p) + R2/MAE/RMSE 주석
- 콘솔에는 Top-10 요약, 산점도는 Top-N 그리드 PNG + 전체 피처 PDF 페이징
"""

import os
import sys
import warnings
from datetime import datetime
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import koreanize_matplotlib
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from matplotlib.backends.backend_pdf import PdfPages

warnings.filterwarnings("ignore", category=UserWarning)
np.random.seed(42)

# ------------------------- Utilities ------------------------- #

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)
    return path

def savefig_safely(fig_path, dpi=300, bbox_inches='tight'):
    try:
        plt.savefig(fig_path, dpi=dpi, bbox_inches=bbox_inches)
    except PermissionError:
        alt_dir = os.path.expanduser("~/GaitScanner_outputs")
        ensure_dir(alt_dir)
        alt_path = os.path.join(alt_dir, os.path.basename(fig_path))
        plt.savefig(alt_path, dpi=dpi, bbox_inches=bbox_inches)
        print(f"⚠️ PermissionError → 저장 경로 변경: {alt_path}")

# 추세선 후보 학습/예측
def _fit_predict_curve(x_train, y_train, x_test, kind="linear"):
    x_train = np.asarray(x_train).reshape(-1, 1)
    x_test  = np.asarray(x_test).reshape(-1, 1)

    if kind == "linear":
        mdl = LinearRegression().fit(x_train, y_train)
        yhat = mdl.predict(x_test)

    elif kind == "poly2":
        mdl = make_pipeline(PolynomialFeatures(2, include_bias=False), LinearRegression())
        mdl.fit(x_train, y_train)
        yhat = mdl.predict(x_test)

    elif kind == "poly3":
        mdl = make_pipeline(PolynomialFeatures(3, include_bias=False), LinearRegression())
        mdl.fit(x_train, y_train)
        yhat = mdl.predict(x_test)

    elif kind == "log1p":
        f = lambda z: np.log1p(np.clip(z, a_min=0, a_max=None))
        mdl = LinearRegression().fit(f(x_train), y_train)
        yhat = mdl.predict(f(x_test))
    else:
        raise ValueError(kind)

    return yhat

def best_trendline_with_metrics(x_train, y_train, x_valid, y_valid, x_test, y_test):
    """
    Linear / Poly2 / Poly3 / Log1p 중 'Valid R²'가 가장 큰 형태를 선택한 뒤,
    선택된 형태로 Test 지표(R²/MAE/RMSE)와 곡선을 반환.
    """
    kinds = ["linear", "poly2", "poly3", "log1p"]

    # --- 1) Valid에서 형태 선택 ---
    # (Valid 샘플이 비면 Train을 임시 Valid로 사용해 깨짐 방지)
    x_valid = np.asarray(x_valid); y_valid = np.asarray(y_valid)
    if y_valid is None or len(y_valid) < 2:
        x_valid, y_valid = np.asarray(x_train), np.asarray(y_train)

    best_kind, best_r2_val = None, -np.inf
    for k in kinds:
        yhat_val = _fit_predict_curve(x_train, y_train, x_valid, k)
        r2_val = r2_score(y_valid, yhat_val) if len(y_valid) > 1 else -np.inf
        if r2_val > best_r2_val:
            best_kind, best_r2_val = k, r2_val

    # --- 2) 선택된 형태로 Test 성능 산출 + 곡선 좌표 ---
    yhat_tst = _fit_predict_curve(x_train, y_train, x_test, best_kind)
    r2_tst   = r2_score(y_test, yhat_tst) if len(y_test) > 1 else -np.inf
    mae_tst  = mean_absolute_error(y_test, yhat_tst)
    rmse_tst = ((y_test - yhat_tst) ** 2).mean() ** 0.5

    order = np.argsort(x_test)
    return {
        "kind": best_kind,
        "valid_R2": best_r2_val,
        "R2": r2_tst,
        "MAE": mae_tst,
        "RMSE": rmse_tst,
        "x_sorted": np.asarray(x_test)[order].ravel(),
        "yhat_sorted": np.asarray(yhat_tst)[order].ravel()
    }

# ------------------------- Analyzer ------------------------- #

class VelocityAutoMLAnalyzer:
    def __init__(self, csv_path, test_list_path, out_root=None, topn_grid=12):
        self.csv_path = csv_path
        self.test_list_path = test_list_path
        self.run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.out_root = out_root or os.getcwd()
        self.out_dir = ensure_dir(os.path.join(self.out_root, f"outputs_{self.run_ts}"))
        self.topn_grid = topn_grid

        self.df = None
        self.train_df = None
        self.valid_df = None
        self.test_df = None
        self.performance_results = pd.DataFrame()

        # 부드러운 색상 팔레트
        self.soft_colors = [
            "#7DB9DE", "#F0908D", "#BFA0DA", "#8FD3A5",
            "#F4C67A", "#9AD0EC", "#F6A6B2", "#C7CEEA",
            "#B5EAD7", "#FFDAC1", "#E2F0CB", "#FFB7B2"
        ]

    # ---------- Data ---------- #
    def load_and_split(self):
        if not os.path.exists(self.csv_path):
            print(f"❌ CSV 파일을 찾을 수 없습니다: {self.csv_path}")
            return False
        if not os.path.exists(self.test_list_path):
            print(f"❌ test_vids.txt을 찾을 수 없습니다: {self.test_list_path}")
            return False

        df = pd.read_csv(self.csv_path, low_memory=False).copy()

        # 필수 컬럼 체크
        for col in ["VideoFile", "Velocity"]:
            if col not in df.columns:
                print(f"❌ 필수 컬럼 누락: {col}")
                return False

        # Video_Id 생성
        df["Video_Id"] = df["VideoFile"].astype(str).apply(lambda x: x.split("/")[-1].replace(".avi", ""))

        with open(self.test_list_path, "r") as f:
            test_ids = [line.strip() for line in f if line.strip()]

        test_df = df[df["Video_Id"].isin(test_ids)].copy()
        train_valid_df = df[~df["Video_Id"].isin(test_ids)].copy()

        if len(test_df) == 0 or len(train_valid_df) == 0:
            print("❌ Test 또는 Train/Valid가 비어 있습니다. test_vids.txt를 확인하세요.")
            return False

        train_df, valid_df = train_test_split(train_valid_df, test_size=0.2, random_state=42)

        self.df = df
        self.train_df = train_df
        self.valid_df = valid_df
        self.test_df = test_df

        n_feat = self.df.select_dtypes(include=[np.number]).shape[1]
        print(f"✅ 데이터 로드 완료 | Train: {len(train_df)}, Valid: {len(valid_df)}, Test: {len(test_df)}, Numeric features: {n_feat}")
        return True

    # ---------- AutoML (single-feature regressors) ---------- #
    def _models_dict(self):
        # 표준화 필요한 모델은 파이프라인으로 감쌈
        return {
            "Linear": LinearRegression(),
            "Ridge": Ridge(alpha=1.0),
            "Lasso": Lasso(alpha=0.001, max_iter=10000),
            "KNN": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=15)),
            "DecisionTree": DecisionTreeRegressor(max_depth=6, random_state=42),
            "RandomForest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
            "GradientBoost": GradientBoostingRegressor(random_state=42),
            "SVR": make_pipeline(StandardScaler(), SVR(C=5.0, epsilon=0.5)),
            "Poly2": make_pipeline(PolynomialFeatures(2, include_bias=False), LinearRegression()),
            "Poly3": make_pipeline(PolynomialFeatures(3, include_bias=False), LinearRegression()),
        }

    def run_automl(self):
        """모든 수치 피처에 대해 단변량 모델 성능 계산(Test 기준)."""
        if self.df is None:
            print("❌ 데이터가 로드되지 않았습니다.")
            return False

        num_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        features = [c for c in num_cols if c != "Velocity"]

        rows = []
        models = self._models_dict()

        for feat in features:
            # 피처별 결측치 제거
            tr = self.train_df[[feat, "Velocity"]].dropna()
            va = self.valid_df[[feat, "Velocity"]].dropna()
            te = self.test_df[[feat, "Velocity"]].dropna()
            if tr.empty or te.empty:
                continue

            X_tr, y_tr = tr[[feat]].values, tr["Velocity"].values
            X_va, y_va = va[[feat]].values, va["Velocity"].values
            X_te, y_te = te[[feat]].values, te["Velocity"].values

            for name, mdl in models.items():
                try:
                    mdl.fit(X_tr, y_tr)
                    # --- Valid 성능(선택/검토용) ---
                    yhat_va = mdl.predict(X_va)
                    valid_r2   = r2_score(y_va, yhat_va) if len(y_va) > 1 else np.nan
                    valid_mae  = mean_absolute_error(y_va, yhat_va)
                    valid_rmse = ((y_va - yhat_va) ** 2).mean() ** 0.5

                    # --- Test 성능(최종 보고용) ---
                    yhat_te = mdl.predict(X_te)
                    test_r2   = r2_score(y_te, yhat_te) if len(y_te) > 1 else np.nan
                    test_mae  = mean_absolute_error(y_te, yhat_te)
                    test_rmse = ((y_te - yhat_te) ** 2).mean() ** 0.5

                    rows.append({
                        "feature": feat, "model": name,
                        # ✅ Valid 지표(선택/검토)
                        "valid_r2": valid_r2, "valid_mae": valid_mae, "valid_rmse": valid_rmse,
                        # ✅ Test 지표(최종 보고)
                        "test_r2": test_r2, "test_mae": test_mae, "test_rmse": test_rmse,
                    })
                except Exception as e:
                    rows.append({
                        "feature": feat, "model": name,
                        "valid_r2": np.nan, "valid_mae": np.nan, "valid_rmse": np.nan,
                        "test_r2": np.nan,  "test_mae":  np.nan,  "test_rmse":  np.nan,
                        "error": str(e)
                    })

        self.performance_results = pd.DataFrame(rows)
        if self.performance_results.empty:
            print("❌ 성능 테이블이 비어 있습니다.")
            return False

        # 저장
        perf_csv = os.path.join(self.out_dir, f"velocity_model_performance_{self.run_ts}.csv")
        self.performance_results.to_csv(perf_csv, index=False)
        print(f"💾 모델×피처 성능 CSV 저장: {perf_csv}")

        # feature별 best 요약과 model별 평균 요약도 저장
        feature_summary = (self.performance_results.sort_values(["feature", "valid_r2"], ascending=[True, False])
                           .groupby("feature").head(1).reset_index(drop=True))
        feature_csv = os.path.join(self.out_dir, f"velocity_feature_performance_{self.run_ts}.csv")
        feature_summary.to_csv(feature_csv, index=False)
        print(f"💾 피처별 최고 성능 CSV 저장: {feature_csv}")

        model_summary = (
            self.performance_results
            .groupby("model")[["valid_r2","test_r2","valid_mae","test_mae","valid_rmse","test_rmse"]]
            .mean()
            .sort_values("valid_r2", ascending=False)
        )
        model_csv = os.path.join(self.out_dir, f"velocity_model_summary_{self.run_ts}.csv")
        model_summary.to_csv(model_csv)
        print(f"💾 모델별 평균 성능 CSV 저장: {model_csv}")

        # 콘솔 Top-10
        top10 = feature_summary.sort_values("valid_r2", ascending=False).head(10)
        print("\n📊 Top-10 (선택=Valid R², 보고=Test 지표)")
        for i, r in enumerate(top10.itertuples(index=False), 1):
            print(f" {i:02d}. {r.feature:20s} {r.model:12s}  "
                f"Valid R²={r.valid_r2:.3f} | Test R²={r.test_r2:.3f}  "
                f"Test MAE={r.test_mae:.2f}  RMSE={r.test_rmse:.2f}")

        return True

    # ---------- Heatmaps ---------- #
    def create_performance_heatmap(self, metric='test_r2', palette='cool',
                                   figsize=(26, 12), annot=False,
                                   xtick_fontsize=7, ytick_fontsize=10, rotate_xticks=90):
        if self.performance_results.empty:
            print("❌ 분석 결과가 없습니다.")
            return

        print(f"🖼️ 히트맵 생성: {metric.upper()}")
        heatmap = self.performance_results.pivot(index='model', columns='feature', values=metric).fillna(0)

        # 정렬 로직 동일 ...
        feature_order = (self.performance_results.groupby('feature')[metric].max()
                        .sort_values(ascending=False).index.tolist())
        model_order = (self.performance_results.groupby('model')[metric].mean()
                    .sort_values(ascending=False).index.tolist())
        heatmap = heatmap.loc[model_order, feature_order]

        # ✅ (추가) 숫자 포맷 & 글꼴 크기 자동 조절
        fmt = ".3f" if metric.endswith("r2") else ".1f"
        n_feat = heatmap.shape[1]
        # 칸이 많을수록 글씨를 줄임 (원하면 임계값 조정 가능)
        ann_size = 9 if n_feat <= 15 else 8 if n_feat <= 25 else 7 if n_feat <= 40 else 6 if n_feat <= 60 else 5

        # 컬러맵 동일 ...
        if metric.endswith("r2"):
            cmap = sns.color_palette("light:steelblue", as_cmap=True)
            vmin, vmax = 0, 1
        else:
            cmap = sns.color_palette("flare", as_cmap=True)
            vmin, vmax = None, None

        plt.figure(figsize=figsize)
        ax = sns.heatmap(
            heatmap,
            annot=annot,                 # 숫자 표시 on/off는 인자로 제어
            fmt=fmt,                     # 숫자 포맷
            annot_kws={"size": ann_size},# 글씨 크기
            cmap=cmap, vmin=vmin, vmax=vmax,
            cbar_kws={'label': metric.upper()}, linewidths=0.4
        )
        plt.title(f"AutoML 성능 히트맵: {metric.upper()}", fontsize=18, fontweight="bold", pad=16)
        plt.xlabel("Features", fontsize=12, fontweight="bold")
        plt.ylabel("Models", fontsize=12, fontweight="bold")
        plt.xticks(rotation=rotate_xticks, ha="right", fontsize=xtick_fontsize)
        plt.yticks(fontsize=ytick_fontsize)

        # 전체 최고값 강조 박스
        data = heatmap.values
        max_val = np.nanmax(data)
        pos = np.where(data == max_val)
        if len(pos[0]) > 0:
            r, c = pos[0][0], pos[1][0]
            ax.add_patch(plt.Rectangle((c, r), 1, 1, fill=False, edgecolor='red', lw=3))

        plt.tight_layout()
        fname = os.path.join(self.out_dir, f"velocity_automl_heatmap_{metric}_{self.run_ts}.png")
        savefig_safely(fname, dpi=300)
        plt.close()
        print(f"   💾 저장: {fname}")

    # ---------- Scatter (grid & pdf) ---------- #
    def _draw_scatter_with_best_trend(self, ax, feature, color):
        # 데이터 분할
        tr = self.train_df[[feature, "Velocity"]].dropna()
        va = self.valid_df[[feature, "Velocity"]].dropna()
        te = self.test_df[[feature, "Velocity"]].dropna()

        if tr.empty or te.empty:
            ax.set_visible(False)
            return

        x_tr, y_tr = tr[feature].values, tr["Velocity"].values
        if va.empty:
            x_va, y_va = x_tr, y_tr  # (가드) valid이 비면 train으로 대체
        else:
            x_va, y_va = va[feature].values, va["Velocity"].values
        x_te, y_te = te[feature].values, te["Velocity"].values

        # 산점도: Test 기준
        ax.scatter(x_te, y_te, s=12, alpha=0.45, color=color)

        # 추세선 선택=Valid, 지표/선=Test
        best = best_trendline_with_metrics(x_tr, y_tr, x_va, y_va, x_te, y_te)
        ax.plot(best["x_sorted"], best["yhat_sorted"], "r-", lw=2)

        # 주석: Valid 선택 근거 + Test 최종 지표
        note = (f"Trend: {best['kind']}  "
                f"Valid R²={best['valid_R2']:.3f} | "
                f"Test R²={best['R2']:.3f} | MAE={best['MAE']:.1f} | RMSE={best['RMSE']:.1f}")
        ax.text(0.02, 0.98, note, transform=ax.transAxes, va="top", ha="left",
                fontsize=9, bbox=dict(facecolor="white", alpha=0.85, edgecolor="gray"))

        ax.set_title(f"{feature} → Velocity (추세선)", fontsize=12, fontweight="bold")
        ax.set_xlabel(feature, fontsize=10)
        ax.set_ylabel("Velocity (cm/s)", fontsize=10)
        ax.grid(alpha=0.3)

    def _draw_scatter_velocity_to_feature(self, ax, feature, color):
        """
        Velocity(x) -> Feature(y) 방향의 산점도 + (Valid R²로 선택한) 추세선.
        - 선택: Valid R² 최대 형태(Linear/Poly2/Poly3/Log1p)
        - 표시는 Test 기준 지표(R²/MAE/RMSE)
        """
        # 데이터 분할
        tr = self.train_df[[feature, "Velocity"]].dropna()
        va = self.valid_df[[feature, "Velocity"]].dropna()
        te = self.test_df[[feature, "Velocity"]].dropna()

        if tr.empty or te.empty:
            ax.set_visible(False)
            return

        # x=Velocity, y=Feature
        x_tr, y_tr = tr["Velocity"].values, tr[feature].values
        if va.empty:
            x_va, y_va = x_tr, y_tr  # (가드) valid 비면 train으로 대체
        else:
            x_va, y_va = va["Velocity"].values, va[feature].values
        x_te, y_te = te["Velocity"].values, te[feature].values

        # 산점도 (Test)
        ax.scatter(x_te, y_te, s=12, alpha=0.45, color=color)

        # 추세선: 선택=Valid, 지표=Test
        best = best_trendline_with_metrics(x_tr, y_tr, x_va, y_va, x_te, y_te)
        ax.plot(best["x_sorted"], best["yhat_sorted"], "r-", lw=2)

        note = (f"Trend: {best['kind']}  "
                f"Valid R²={best['valid_R2']:.3f} | "
                f"Test R²={best['R2']:.3f} | MAE={best['MAE']:.2f} | RMSE={best['RMSE']:.2f}")
        ax.text(0.02, 0.98, note, transform=ax.transAxes, va="top", ha="left",
                fontsize=9, bbox=dict(facecolor="white", alpha=0.85, edgecolor="gray"))

        ax.set_title(f"Velocity → {feature} (추세선)", fontsize=12, fontweight="bold")
        ax.set_xlabel("Velocity (cm/s)", fontsize=10)
        ax.set_ylabel(feature, fontsize=10)
        ax.grid(alpha=0.3)


    def create_scatter_grid(self, top_n=12):
        """상위 N개 피처로 3x4 그리드 PNG 생성"""
        if self.performance_results.empty:
            print("❌ 분석 결과가 없습니다.")
            return

        order = (self.performance_results.sort_values(["feature", "test_r2"], ascending=[True, False])
                 .groupby("feature").head(1).sort_values("test_r2", ascending=False)["feature"].tolist())
        order = order[:top_n]
        if not order:
            print("❌ 그릴 피처가 없습니다.")
            return

        fig, axes = plt.subplots(3, 4, figsize=(22, 16))
        axes = axes.flatten()

        for i, feat in enumerate(order):
            self._draw_scatter_with_best_trend(axes[i], feat, self.soft_colors[i % len(self.soft_colors)])

        # 남는 축 숨김
        for j in range(len(order), len(axes)):
            axes[j].set_visible(False)

        plt.suptitle("피처별 Velocity — 산점도 + 자동 추세선 (상위 N)", fontsize=20, fontweight="bold", y=0.995)
        plt.tight_layout(rect=[0, 0.03, 1, 0.97])
        out_png = os.path.join(self.out_dir, f"velocity_prediction_scatter_grid_{self.run_ts}.png")
        savefig_safely(out_png, dpi=200)
        plt.close()
        print(f"💾 산점도 그리드 저장: {out_png}")

    def create_scatter_pdf(self, top_n=None, per_page=12):
        """전체(또는 상위 N) 피처에 대해 PDF 페이징 저장"""
        if self.performance_results.empty:
            print("❌ 분석 결과가 없습니다.")
            return

        # 피처 순서
        order = (self.performance_results.sort_values(["feature", "test_r2"], ascending=[True, False])
                 .groupby("feature").head(1).sort_values("test_r2", ascending=False)["feature"].tolist())
        if top_n is not None:
            order = order[:top_n]
        total = len(order)
        if total == 0:
            print("❌ 그릴 피처가 없습니다.")
            return

        pdf_name = "velocity_prediction_scatter_ALL" if top_n is None else f"velocity_prediction_scatter_top{top_n}"
        pdf_path = os.path.join(self.out_dir, f"{pdf_name}_{self.run_ts}.pdf")

        try:
            with PdfPages(pdf_path) as pdf:
                pages = int(np.ceil(total / per_page))
                for p in range(pages):
                    fig, axes = plt.subplots(3, 4, figsize=(22, 16))
                    axes = axes.flatten()
                    subset = order[p*per_page : min((p+1)*per_page, total)]
                    for i, feat in enumerate(subset):
                        self._draw_scatter_with_best_trend(axes[i], feat, self.soft_colors[i % len(self.soft_colors)])
                    for j in range(len(subset), len(axes)):
                        axes[j].set_visible(False)
                    plt.suptitle(f"피처별 Velocity 예측 (page {p+1}/{pages})", fontsize=18, fontweight='bold', y=0.995)
                    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
                    pdf.savefig(fig)
                    plt.close(fig)
            print(f"💾 산점도 PDF 저장: {pdf_path}")
        except PermissionError:
            alt_dir = ensure_dir(os.path.expanduser("~/GaitScanner_outputs"))
            pdf_path2 = os.path.join(alt_dir, f"{pdf_name}_{self.run_ts}.pdf")
            with PdfPages(pdf_path2) as pdf:
                pages = int(np.ceil(total / per_page))
                for p in range(pages):
                    fig, axes = plt.subplots(3, 4, figsize=(22, 16))
                    axes = axes.flatten()
                    subset = order[p*per_page : min((p+1)*per_page, total)]
                    for i, feat in enumerate(subset):
                        self._draw_scatter_with_best_trend(axes[i], feat, self.soft_colors[i % len(self.soft_colors)])
                    for j in range(len(subset), len(axes)):
                        axes[j].set_visible(False)
                    plt.suptitle(f"피처별 Velocity 예측 (page {p+1}/{pages})", fontsize=18, fontweight='bold', y=0.995)
                    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
                    pdf.savefig(fig)
                    plt.close(fig)
            print(f"⚠️ 권한 문제로 경로 변경 저장: {pdf_path2}")
    


    def create_scatter_grid_v2f(self, top_n=12):
        """
        Velocity -> Feature(각 피처) 방향의 산점도 그리드 PNG
        - 피처 선정은 기존 결과(performance_results)의 상위 피처 순서를 재사용(비교 용이)
        """
        if self.performance_results.empty:
            print("❌ 분석 결과가 없습니다.")
            return

        order = (self.performance_results.sort_values(["feature", "test_r2"], ascending=[True, False])
                .groupby("feature").head(1).sort_values("test_r2", ascending=False)["feature"].tolist())
        order = order[:top_n]
        if not order:
            print("❌ 그릴 피처가 없습니다.")
            return

        fig, axes = plt.subplots(3, 4, figsize=(22, 16))
        axes = axes.flatten()
        for i, feat in enumerate(order):
            self._draw_scatter_velocity_to_feature(axes[i], feat, self.soft_colors[i % len(self.soft_colors)])
        for j in range(len(order), len(axes)):
            axes[j].set_visible(False)

        plt.suptitle("Velocity → Feature — 산점도 + 자동 추세선 (상위 N)", fontsize=20, fontweight="bold", y=0.995)
        plt.tight_layout(rect=[0, 0.03, 1, 0.97])
        out_png = os.path.join(self.out_dir, f"feature_prediction_from_velocity_scatter_grid_{self.run_ts}.png")
        savefig_safely(out_png, dpi=200)
        plt.close()
        print(f"💾 산점도 그리드(V→F) 저장: {out_png}")


    def create_scatter_pdf_v2f(self, top_n=None, per_page=12):
        """
        Velocity -> Feature(각 피처) 방향의 산점도 PDF (전체 또는 상위 N)
        """
        if self.performance_results.empty:
            print("❌ 분석 결과가 없습니다.")
            return

        order = (self.performance_results.sort_values(["feature", "test_r2"], ascending=[True, False])
                .groupby("feature").head(1).sort_values("test_r2", ascending=False)["feature"].tolist())
        if top_n is not None:
            order = order[:top_n]

        total = len(order)
        if total == 0:
            print("❌ 그릴 피처가 없습니다.")
            return

        pdf_name = "feature_prediction_from_velocity_ALL" if top_n is None else f"feature_prediction_from_velocity_top{top_n}"
        pdf_path = os.path.join(self.out_dir, f"{pdf_name}_{self.run_ts}.pdf")

        try:
            with PdfPages(pdf_path) as pdf:
                pages = int(np.ceil(total / per_page))
                for p in range(pages):
                    fig, axes = plt.subplots(3, 4, figsize=(22, 16))
                    axes = axes.flatten()
                    subset = order[p*per_page : min((p+1)*per_page, total)]
                    for i, feat in enumerate(subset):
                        self._draw_scatter_velocity_to_feature(axes[i], feat, self.soft_colors[i % len(self.soft_colors)])
                    for j in range(len(subset), len(axes)):
                        axes[j].set_visible(False)
                    plt.suptitle(f"Velocity → Feature 예측 (page {p+1}/{pages})", fontsize=18, fontweight='bold', y=0.995)
                    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
                    pdf.savefig(fig)
                    plt.close(fig)
            print(f"💾 산점도 PDF(V→F) 저장: {pdf_path}")
        except PermissionError:
            alt_dir = ensure_dir(os.path.expanduser("~/GaitScanner_outputs"))
            pdf_path2 = os.path.join(alt_dir, f"{pdf_name}_{self.run_ts}.pdf")
            with PdfPages(pdf_path2) as pdf:
                pages = int(np.ceil(total / per_page))
                for p in range(pages):
                    fig, axes = plt.subplots(3, 4, figsize=(22, 16))
                    axes = axes.flatten()
                    subset = order[p*per_page : min((p+1)*per_page, total)]
                    for i, feat in enumerate(subset):
                        self._draw_scatter_velocity_to_feature(axes[i], feat, self.soft_colors[i % len(self.soft_colors)])
                    for j in range(len(subset), len(axes)):
                        axes[j].set_visible(False)
                    plt.suptitle(f"Velocity → Feature 예측 (page {p+1}/{pages})", fontsize=18, fontweight='bold', y=0.995)
                    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
                    pdf.savefig(fig)
                    plt.close(fig)
            print(f"⚠️ 권한 문제로 경로 변경 저장: {pdf_path2}")
    

    # ---------- Orchestration ---------- #
    def run_complete_analysis(self):
        if not self.load_and_split():
            return False
        if not self.run_automl():
            return False

        # 히트맵: R²/MAE
        self.create_performance_heatmap('test_r2', palette='cool', figsize=(26, 12), annot=True, xtick_fontsize=7)
        self.create_performance_heatmap('test_mae', palette='warm', figsize=(26, 12), annot=True, xtick_fontsize=7)

        # 🔹 히트맵: Valid (선택/검토용)
        self.create_performance_heatmap('valid_r2', palette='cool', figsize=(26,12), annot=True, xtick_fontsize=7)
        self.create_performance_heatmap('valid_mae', palette='warm', figsize=(26,12), annot=True, xtick_fontsize=7)

        # 산점도: 그리드(Top-N) + 전체 PDF, Feature -> Velocity
        self.create_scatter_grid(top_n=self.topn_grid)
        self.create_scatter_pdf(top_n=None, per_page=12)

        # --- 추가: Velocity -> Feature ---
        self.create_scatter_grid_v2f(top_n=self.topn_grid)
        self.create_scatter_pdf_v2f(top_n=None, per_page=12)

        return True

# ------------------------- CLI ------------------------- #

def parse_args():
    ap = argparse.ArgumentParser(description="Velocity AutoML & Visualization")
    ap.add_argument("--csv", default="../gaitrite_full_dataset.csv", help="CSV path")
    ap.add_argument("--test_list", default="../test_vids.txt", help="test vids list")
    ap.add_argument("--out_root", default=None, help="output root dir (default: cwd)")
    ap.add_argument("--topn_grid", type=int, default=12, help="scatter grid top-N")
    return ap.parse_args()

def main():
    args = parse_args()
    analyzer = VelocityAutoMLAnalyzer(
        csv_path=args.csv,
        test_list_path=args.test_list,
        out_root=args.out_root,
        topn_grid=args.topn_grid
    )
    ok = analyzer.run_complete_analysis()
    if ok:
        print("\n✅ 완료! 결과는 폴더에 저장되었습니다:")
        print(f"   {analyzer.out_dir}")
    else:
        sys.exit(1)

if __name__ == "__main__":
    main()