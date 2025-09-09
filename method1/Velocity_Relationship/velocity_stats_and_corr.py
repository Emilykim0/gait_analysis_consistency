# -*- coding: utf-8 -*-
"""
Velocity 분포 & 상관분석 시각화
- (1) Velocity 히스토그램 + 평균선(점선)
- (2) Velocity vs 각 수치형 피처 상관(피어슨/스피어만) 계산
- (3) 상관 결과 CSV 저장 + 막대그래프 + 히트맵(숫자 표기)

기본은 전체 데이터 기준(all). 필요시 --split 으로 train/test 선택 가능.
"""

import os
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 한글 폰트가 필요하면 주석 해제
try:
    import koreanize_matplotlib  # noqa: F401
except Exception:
    pass

# ------------------------- 유틸 ------------------------- #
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

# ------------------------- 데이터 로드/분할 ------------------------- #
def load_df(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    if "Velocity" not in df.columns:
        raise ValueError("CSV에 'Velocity' 컬럼이 없습니다.")
    return df

def split_df(df: pd.DataFrame, test_list_path: str | None, split: str) -> pd.DataFrame:
    """
    split: 'all' | 'train' | 'test'
    test_list_path가 없으면 항상 all 로 처리
    """
    if split == "all" or not test_list_path:
        return df.copy()

    if "VideoFile" not in df.columns:
        raise ValueError("분할을 위해 'VideoFile' 컬럼이 필요합니다.")

    # Video_Id 생성
    vid = df["VideoFile"].astype(str).apply(lambda x: x.split("/")[-1].replace(".avi", ""))
    df = df.copy()
    df["Video_Id"] = vid

    with open(test_list_path, "r") as f:
        test_ids = [line.strip() for line in f if line.strip()]

    if split == "test":
        return df[df["Video_Id"].isin(test_ids)].copy()
    else:  # 'train'
        return df[~df["Video_Id"].isin(test_ids)].copy()

# ------------------------- 시각화 ------------------------- #
def plot_velocity_hist(df: pd.DataFrame, out_dir: str, split_tag: str):
    s = df["Velocity"].dropna().astype(float)
    mu = float(s.mean())

    plt.figure(figsize=(10, 5.5))
    plt.hist(s, bins="auto", alpha=0.75, edgecolor="white")
    plt.axvline(mu, color="red", linestyle="--", linewidth=2, label=f"Mean: {mu:.1f}")
    plt.title(f"Velocity 분포 (split={split_tag})", fontsize=16, fontweight="bold")
    plt.xlabel("Velocity (cm/s)")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()
    out = os.path.join(out_dir, f"velocity_hist_{split_tag}.png")
    savefig_safely(out, dpi=200)
    plt.close()
    print(f"💾 히스토그램 저장: {out}")

def compute_correlations(df: pd.DataFrame) -> pd.DataFrame:
    num = df.select_dtypes(include=[np.number]).copy()
    if "Velocity" not in num.columns:
        raise ValueError("수치형 컬럼 중 'Velocity'가 없습니다.")

    pearson = num.corr(method="pearson")["Velocity"].drop(labels="Velocity")
    spearman = num.corr(method="spearman")["Velocity"].drop(labels="Velocity")

    out = pd.DataFrame({
        "feature": pearson.index,
        "pearson_r": pearson.values,
        "spearman_rho": spearman.reindex(pearson.index).values
    })
    out["abs_pearson"] = out["pearson_r"].abs()
    out["abs_spearman"] = out["spearman_rho"].abs()
    return out.sort_values("abs_pearson", ascending=False).reset_index(drop=True)

def plot_corr_bar(cdf: pd.DataFrame, out_dir: str, split_tag: str, kind="pearson_r"):
    cdf = cdf.sort_values(kind, ascending=False)
    height = max(6, 0.35 * len(cdf))
    plt.figure(figsize=(12, height))
    colors = np.where(cdf[kind] >= 0, "#5DADE2", "#E57373")  # 양/음 색상
    plt.barh(cdf["feature"], cdf[kind], color=colors)
    plt.gca().invert_yaxis()
    plt.xlim(-1.0, 1.0)
    plt.xlabel(f"{kind} (Velocity와의 상관)")
    plt.title(f"Velocity와 피처 상관 — {kind} (split={split_tag})", fontsize=15, fontweight="bold")
    # 값 라벨(작게)
    for i, v in enumerate(cdf[kind].values):
        plt.text(v, i, f" {v:.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=8)
    plt.tight_layout()
    out = os.path.join(out_dir, f"velocity_corr_bar_{kind}_{split_tag}.png")
    savefig_safely(out, dpi=250)
    plt.close()
    print(f"💾 상관 막대그래프 저장: {out}")

def plot_corr_heatmap(cdf: pd.DataFrame, out_dir: str, split_tag: str):
    """
    2 x N 히트맵: 위=pearson, 아래=spearman. 각 칸 숫자 표시(작은 글씨).
    """
    data = pd.DataFrame({
        "Pearson": cdf.set_index("feature")["pearson_r"],
        "Spearman": cdf.set_index("feature")["spearman_rho"]
    }).T  # (2, N)

    n_feat = data.shape[1]
    ann_size = 9 if n_feat <= 15 else 8 if n_feat <= 25 else 7 if n_feat <= 40 else 6 if n_feat <= 60 else 5

    plt.figure(figsize=(max(14, 0.6 * n_feat), 4.8))
    ax = sns.heatmap(
        data,
        vmin=-1, vmax=1, cmap="coolwarm",
        annot=True, fmt=".3f", annot_kws={"size": ann_size},
        cbar_kws={"label": "Correlation with Velocity"},
        linewidths=0.4
    )
    plt.title(f"Velocity와 피처 상관 히트맵 (split={split_tag})", fontsize=15, fontweight="bold", pad=10)
    plt.xlabel("Features")
    plt.ylabel("Metric")
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(fontsize=10)
    plt.tight_layout()
    out = os.path.join(out_dir, f"velocity_corr_heatmap_{split_tag}.png")
    savefig_safely(out, dpi=300)
    plt.close()
    print(f"💾 상관 히트맵 저장: {out}")

# ------------------------- 메인 ------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Velocity 통계 & 상관 시각화")
    ap.add_argument("--csv", default="../gaitrite_full_dataset.csv", help="CSV 경로")
    ap.add_argument("--test_list", default=None, help="test_vids.txt 경로(선택)")
    ap.add_argument("--split", choices=["all", "train", "test"], default="all",
                    help="상관/히스토그램 계산 기준 데이터 범위")
    ap.add_argument("--out_root", default=None, help="출력 루트 폴더(기본: 현재 폴더)")
    args = ap.parse_args()

    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = args.out_root or os.getcwd()
    out_dir = ensure_dir(os.path.join(out_root, f"outputs_corr_{run_ts}"))

    # 데이터 준비
    df = load_df(args.csv)
    df_use = split_df(df, args.test_list, args.split)
    split_tag = args.split

    # (1) Velocity 히스토그램
    plot_velocity_hist(df_use, out_dir, split_tag)

    # (2) 상관 계산 + 저장
    corr_df = compute_correlations(df_use)
    csv_path = os.path.join(out_dir, f"velocity_correlations_{split_tag}.csv")
    corr_df.to_csv(csv_path, index=False)
    print(f"💾 상관 CSV 저장: {csv_path}")

    # (3) 시각화: 막대 + 히트맵
    plot_corr_bar(corr_df, out_dir, split_tag, kind="pearson_r")
    plot_corr_bar(corr_df, out_dir, split_tag, kind="spearman_rho")
    plot_corr_heatmap(corr_df, out_dir, split_tag)

    print("\n✅ 완료! 결과 폴더:", out_dir)

if __name__ == "__main__":
    main()
