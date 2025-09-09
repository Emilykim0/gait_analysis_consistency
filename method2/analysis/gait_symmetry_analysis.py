#!/usr/bin/env python3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
import os
from scipy import stats
warnings.filterwarnings('ignore')

# 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['axes.unicode_minus'] = False

# 색상 팔레트 정의
COLOR_PALETTES = {
    'warm': ["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"],
    'cool': ["#bee9e8", "#62b6cb", "#1b4965", "#cae9ff", "#5fa8d3"], 
    'soft': ["#cdb4db", "#ffc8dd", "#ffafcc", "#bde0fe", "#a2d2ff"]
}

# 결과 저장 디렉토리 설정
RESULTS_DIR = "results/symmetry"
os.makedirs(RESULTS_DIR, exist_ok=True)

def load_datasets():
    """데이터셋 로드 (좌우 분리된 데이터 우선)"""
    print("Loading datasets for symmetry analysis...")
    
    try:
        base_path = "../exports/combined_data"
        datasets = {}
        
        # 좌우 분리 데이터가 있는 파일들 우선
        csv_files = [
            'summary_lr_combined.csv',
            'GAITRite_combined.csv',  # 좌우 변수들 포함
            'summary_lr_mapA_combined.csv',
            'summary_lr_mapB_combined.csv'
        ]
        
        for csv_file in csv_files:
            file_path = os.path.join(base_path, csv_file)
            if os.path.exists(file_path):
                df = pd.read_csv(file_path)
                dataset_name = csv_file.replace('_combined.csv', '')
                datasets[dataset_name] = df
                print(f"{dataset_name}: {len(df):,} rows")
        
        return datasets
    except Exception as e:
        print(f"Error loading data: {e}")
        return {}

def remove_outliers_domain_knowledge(df):
    """도메인 지식 기반 이상치 제거 (대칭성 분석용)"""
    df_clean = df.copy()
    initial_count = len(df_clean)
    
    # 생리학적으로 불가능한 값들 제거
    if 'Velocity' in df_clean.columns:
        df_clean = df_clean[(df_clean['Velocity'] >= 0) & (df_clean['Velocity'] <= 200)]
    
    # Step Time 정상 범위
    for col in ['Step_Time_L', 'Step_Time_R']:
        if col in df_clean.columns:
            df_clean = df_clean[(df_clean[col] >= 0.2) & (df_clean[col] <= 3.0)]
    
    # Stride Length 정상 범위
    for col in ['Stride_Len_L', 'Stride_Len_R']:
        if col in df_clean.columns:
            df_clean = df_clean[(df_clean[col] >= 20) & (df_clean[col] <= 200)]
    
    # Support % 정상 범위
    for col in df_clean.columns:
        if any(keyword in col for keyword in ['Supp_Perc', 'Support', 'Swing_Perc', 'Stance_Perc']):
            df_clean = df_clean[(df_clean[col] >= 0) & (df_clean[col] <= 100)]
    
    # 압력 비율 정상 범위 (0-1)
    for col in df_clean.columns:
        if col.startswith('ratio_') and ('_L' in col or '_R' in col):
            df_clean = df_clean[(df_clean[col] >= 0) & (df_clean[col] <= 1)]
    
    removed_count = initial_count - len(df_clean)
    removal_rate = (removed_count / initial_count) * 100
    
    print(f"Outlier removal: {removed_count:,} rows removed ({removal_rate:.1f}%)")
    print(f"Remaining data: {len(df_clean):,} rows")
    
    return df_clean

def define_velocity_groups(df, velocity_col='Velocity'):
    """속도 구간 정의"""
    df = df.copy()
    
    def categorize_velocity(velocity):
        if pd.isna(velocity):
            return 'Unknown'
        elif velocity < 46:
            return 'Low'
        elif velocity < 100:
            return 'Medium'
        else:
            return 'High'
    
    df['velocity_group'] = df[velocity_col].apply(categorize_velocity)
    
    velocity_colors = {
        'Low': COLOR_PALETTES['warm'][0],    # #264653
        'Medium': COLOR_PALETTES['warm'][1], # #2a9d8f  
        'High': COLOR_PALETTES['warm'][2],   # #e9c46a
        'Unknown': '#cccccc'
    }
    
    return df, velocity_colors

def identify_lr_pairs(df):
    """좌우 쌍 변수 식별"""
    lr_pairs = []
    
    # 컬럼명에서 _L과 _R 쌍 찾기
    left_cols = [col for col in df.columns if col.endswith('_L')]
    
    for left_col in left_cols:
        right_col = left_col.replace('_L', '_R')
        if right_col in df.columns:
            base_name = left_col.replace('_L', '')
            lr_pairs.append({
                'base_name': base_name,
                'left_col': left_col,
                'right_col': right_col
            })
    
    # PercL과 PercR 패턴도 확인
    left_perc_cols = [col for col in df.columns if col.endswith('PercL')]
    for left_col in left_perc_cols:
        right_col = left_col.replace('PercL', 'PercR')
        if right_col in df.columns:
            base_name = left_col.replace('PercL', '')
            lr_pairs.append({
                'base_name': base_name,
                'left_col': left_col,
                'right_col': right_col
            })
    
    return lr_pairs

def calculate_symmetry_indices(df, lr_pairs):
    """대칭성 지수 계산"""
    symmetry_data = []
    
    for pair in lr_pairs:
        left_col = pair['left_col']
        right_col = pair['right_col']
        base_name = pair['base_name']
        
        # 유효한 데이터만 선택
        mask = df[left_col].notna() & df[right_col].notna() & \
               (df[left_col] > 0) & (df[right_col] > 0)
        valid_data = df[mask]
        
        if len(valid_data) < 10:
            continue
        
        left_vals = valid_data[left_col].values
        right_vals = valid_data[right_col].values
        
        # 대칭성 지수들 계산
        # 1. 절대 차이
        abs_diff = np.abs(left_vals - right_vals)
        
        # 2. 상대 차이 (%)
        mean_lr = (left_vals + right_vals) / 2
        rel_diff = (abs_diff / mean_lr) * 100
        
        # 3. 좌우 비율
        lr_ratio = left_vals / right_vals
        
        # 4. Symmetry Index (SI) = 100 × |L-R| / [(L+R)/2]
        symmetry_index = (abs_diff / mean_lr) * 100
        
        symmetry_data.append({
            'base_name': base_name,
            'left_col': left_col,
            'right_col': right_col,
            'sample_size': len(valid_data),
            'mean_abs_diff': np.mean(abs_diff),
            'std_abs_diff': np.std(abs_diff),
            'mean_rel_diff': np.mean(rel_diff),
            'std_rel_diff': np.std(rel_diff),
            'mean_lr_ratio': np.mean(lr_ratio),
            'std_lr_ratio': np.std(lr_ratio),
            'mean_symmetry_index': np.mean(symmetry_index),
            'std_symmetry_index': np.std(symmetry_index),
            'correlation': np.corrcoef(left_vals, right_vals)[0, 1]
        })
    
    return pd.DataFrame(symmetry_data)

def create_lr_scatter_plots(df, lr_pairs, dataset_name, max_plots=12):
    """좌우 산점도 생성 (y=x 대칭선 포함)"""
    print(f"\n=== {dataset_name.upper()} L/R SCATTER PLOTS ===")
    
    # 속도 그룹 정의
    if 'Velocity' in df.columns:
        df_with_groups, velocity_colors = define_velocity_groups(df)
    else:
        df_with_groups = df.copy()
        df_with_groups['velocity_group'] = 'Unknown'
        velocity_colors = {'Unknown': COLOR_PALETTES['warm'][0]}
    
    # 중요한 변수들 우선 선택
    priority_vars = ['Stride_Len', 'Step_Time', 'Swing_Perc', 'Stance_Perc', 'D_Supp_Perc', 
                    'ratio_forefoot', 'ratio_rearfoot', 'ratio_midfoot']
    
    # 우선순위 기반으로 정렬
    sorted_pairs = []
    for priority in priority_vars:
        for pair in lr_pairs:
            if priority in pair['base_name'] and pair not in sorted_pairs:
                sorted_pairs.append(pair)
    
    # 나머지 변수들 추가
    for pair in lr_pairs:
        if pair not in sorted_pairs:
            sorted_pairs.append(pair)
    
    # 최대 개수 제한
    plot_pairs = sorted_pairs[:max_plots]
    
    if not plot_pairs:
        print("No suitable L/R pairs found for plotting")
        return
    
    # 플롯 생성
    n_vars = len(plot_pairs)
    n_cols = 3
    n_rows = (n_vars + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 6*n_rows))
    axes = axes.flatten() if n_vars > 1 else [axes]
    
    for i, pair in enumerate(plot_pairs):
        left_col = pair['left_col']
        right_col = pair['right_col']
        base_name = pair['base_name']
        
        # 유효한 데이터만 선택
        mask = df_with_groups[left_col].notna() & df_with_groups[right_col].notna()
        plot_data = df_with_groups[mask]
        
        if len(plot_data) < 10:
            axes[i].text(0.5, 0.5, f'Insufficient data\n({len(plot_data)} points)', 
                        ha='center', va='center', transform=axes[i].transAxes)
            axes[i].set_title(f'{base_name} L vs R')
            continue
        
        # 속도 그룹별 색상으로 산점도
        for group in ['Low', 'Medium', 'High', 'Unknown']:
            if group in plot_data['velocity_group'].values:
                group_data = plot_data[plot_data['velocity_group'] == group]
                if len(group_data) > 0:
                    axes[i].scatter(group_data[left_col], group_data[right_col], 
                                  c=velocity_colors[group], alpha=0.4, s=20, 
                                  label=f'{group} (n={len(group_data)})')
        
        # y=x 대칭선 그리기
        min_val = min(plot_data[left_col].min(), plot_data[right_col].min())
        max_val = max(plot_data[left_col].max(), plot_data[right_col].max())
        axes[i].plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.8, 
                    linewidth=2, label='Perfect Symmetry (y=x)')
        
        # 상관관계 계산 및 표시
        corr = np.corrcoef(plot_data[left_col], plot_data[right_col])[0, 1]
        
        axes[i].set_xlabel(f'{base_name} Left')
        axes[i].set_ylabel(f'{base_name} Right')
        axes[i].set_title(f'{base_name} L vs R\n(r={corr:.3f}, n={len(plot_data):,})')
        axes[i].legend(fontsize=8, loc='best')
        axes[i].grid(True, alpha=0.3)
        axes[i].set_aspect('equal', adjustable='box')
    
    # 빈 subplot 숨기기
    for i in range(len(plot_pairs), len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    filename = f'{dataset_name}_LR_scatter_plots.png'
    filepath = os.path.join(RESULTS_DIR, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Saved: {filename}")

def create_symmetry_distribution_plots(df, lr_pairs, dataset_name, max_plots=9):
    """대칭성 지수 분포 플롯 생성"""
    print(f"\n=== {dataset_name.upper()} SYMMETRY DISTRIBUTION ===")
    
    # 중요한 변수들 우선 선택
    priority_vars = ['Stride_Len', 'Step_Time', 'Swing_Perc', 'D_Supp_Perc', 
                    'ratio_forefoot', 'ratio_rearfoot']
    
    plot_pairs = []
    for priority in priority_vars:
        for pair in lr_pairs:
            if priority in pair['base_name'] and pair not in plot_pairs:
                plot_pairs.append(pair)
                if len(plot_pairs) >= max_plots:
                    break
        if len(plot_pairs) >= max_plots:
            break
    
    if not plot_pairs:
        print("No suitable pairs for symmetry analysis")
        return
    
    # 플롯 생성
    n_vars = len(plot_pairs)
    n_cols = 3
    n_rows = (n_vars + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 6*n_rows))
    axes = axes.flatten() if n_vars > 1 else [axes]
    
    symmetry_summary = []
    
    for i, pair in enumerate(plot_pairs):
        left_col = pair['left_col']
        right_col = pair['right_col']
        base_name = pair['base_name']
        
        # 유효한 데이터만 선택
        mask = df[left_col].notna() & df[right_col].notna() & \
               (df[left_col] > 0) & (df[right_col] > 0)
        valid_data = df[mask]
        
        if len(valid_data) < 10:
            axes[i].text(0.5, 0.5, f'Insufficient data\n({len(valid_data)} points)', 
                        ha='center', va='center', transform=axes[i].transAxes)
            axes[i].set_title(f'{base_name} Symmetry')
            continue
        
        # 좌우 차이 계산 (L-R)
        diff_values = valid_data[left_col] - valid_data[right_col]
        
        # 히스토그램
        axes[i].hist(diff_values, bins=50, color=COLOR_PALETTES['cool'][1], 
                    alpha=0.7, edgecolor='black', linewidth=0.5)
        
        # 0선 표시 (완전 대칭)
        axes[i].axvline(x=0, color='red', linestyle='--', linewidth=2, 
                       label='Perfect Symmetry')
        
        # 평균과 표준편차 표시
        mean_diff = np.mean(diff_values)
        std_diff = np.std(diff_values)
        axes[i].axvline(x=mean_diff, color='blue', linestyle='-', linewidth=2, 
                       label=f'Mean: {mean_diff:.2f}')
        
        axes[i].set_xlabel(f'{base_name} Difference (L-R)')
        axes[i].set_ylabel('Frequency')
        axes[i].set_title(f'{base_name} L-R Difference\n'
                         f'μ={mean_diff:.2f}±{std_diff:.2f}, n={len(valid_data):,}')
        axes[i].legend(fontsize=8)
        axes[i].grid(True, alpha=0.3)
        
        # 요약 통계 저장
        symmetry_summary.append({
            'Variable': base_name,
            'Sample_Size': len(valid_data),
            'Mean_Difference': round(mean_diff, 3),
            'Std_Difference': round(std_diff, 3),
            'Mean_Abs_Difference': round(np.mean(np.abs(diff_values)), 3),
            'Percent_Within_1SD': round(np.mean(np.abs(diff_values) <= std_diff) * 100, 1)
        })
    
    # 빈 subplot 숨기기
    for i in range(len(plot_pairs), len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    filename = f'{dataset_name}_symmetry_distributions.png'
    filepath = os.path.join(RESULTS_DIR, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Saved: {filename}")
    
    # 요약 통계 CSV 저장
    if symmetry_summary:
        summary_df = pd.DataFrame(symmetry_summary)
        csv_path = os.path.join(RESULTS_DIR, f'{dataset_name}_symmetry_summary.csv')
        summary_df.to_csv(csv_path, index=False)
        print(f"Symmetry summary saved: {csv_path}")
        
        print(f"\nSymmetry Analysis Summary:")
        print("-" * 60)
        for _, row in summary_df.iterrows():
            print(f"{row['Variable']:20s}: μ_diff={row['Mean_Difference']:6.2f}, "
                  f"|diff|={row['Mean_Abs_Difference']:6.2f}")

def analyze_symmetry_by_velocity(df, lr_pairs, dataset_name):
    """속도별 대칭성 분석"""
    print(f"\n=== {dataset_name.upper()} SYMMETRY BY VELOCITY GROUPS ===")
    
    if 'Velocity' not in df.columns:
        print("No Velocity column found")
        return
    
    df_with_groups, velocity_colors = define_velocity_groups(df)
    
    # 중요한 변수들만 선택
    important_pairs = []
    priority_vars = ['Stride_Len', 'Step_Time', 'Swing_Perc', 'D_Supp_Perc']
    
    for priority in priority_vars:
        for pair in lr_pairs:
            if priority in pair['base_name']:
                important_pairs.append(pair)
                break
    
    velocity_symmetry_data = []
    
    for pair in important_pairs:
        left_col = pair['left_col']
        right_col = pair['right_col']
        base_name = pair['base_name']
        
        for group in ['Low', 'Medium', 'High']:
            group_data = df_with_groups[df_with_groups['velocity_group'] == group]
            
            # 유효한 데이터만 선택
            mask = group_data[left_col].notna() & group_data[right_col].notna() & \
                   (group_data[left_col] > 0) & (group_data[right_col] > 0)
            valid_data = group_data[mask]
            
            if len(valid_data) < 10:
                continue
            
            # 좌우 차이 및 대칭성 지수 계산
            diff_values = valid_data[left_col] - valid_data[right_col]
            abs_diff = np.abs(diff_values)
            mean_lr = (valid_data[left_col] + valid_data[right_col]) / 2
            symmetry_index = (abs_diff / mean_lr) * 100
            
            velocity_symmetry_data.append({
                'Variable': base_name,
                'Velocity_Group': group,
                'Sample_Size': len(valid_data),
                'Mean_Difference': round(np.mean(diff_values), 3),
                'Mean_Abs_Difference': round(np.mean(abs_diff), 3),
                'Mean_Symmetry_Index': round(np.mean(symmetry_index), 3),
                'Std_Symmetry_Index': round(np.std(symmetry_index), 3)
            })
    
    # 결과 저장 및 출력
    if velocity_symmetry_data:
        velocity_df = pd.DataFrame(velocity_symmetry_data)
        csv_path = os.path.join(RESULTS_DIR, f'{dataset_name}_symmetry_by_velocity.csv')
        velocity_df.to_csv(csv_path, index=False)
        print(f"Velocity-based symmetry analysis saved: {csv_path}")
        
        print(f"\nSymmetry by Velocity Groups:")
        print("-" * 80)
        for var in velocity_df['Variable'].unique():
            print(f"\n{var}:")
            var_data = velocity_df[velocity_df['Variable'] == var]
            for _, row in var_data.iterrows():
                print(f"  {row['Velocity_Group']:8s}: SI={row['Mean_Symmetry_Index']:5.1f}% "
                      f"(n={row['Sample_Size']:,})")

def main():
    """메인 분석 함수"""
    print("Starting GAITRite Left-Right Symmetry Analysis")
    print("=" * 70)
    
    # 데이터 로드
    datasets = load_datasets()
    if not datasets:
        print("Failed to load datasets!")
        return
    
    # 주요 데이터셋들에 대해 분석
    priority_datasets = 'GAITRite'
    
    for dataset_name in priority_datasets:
        if dataset_name not in datasets:
            continue
            
        df = datasets[dataset_name]
        print(f"\n{'='*70}")
        print(f"ANALYZING: {dataset_name.upper()}")
        print(f"{'='*70}")
        
        # 이상치 제거
        df_clean = remove_outliers_domain_knowledge(df)
        
        # 좌우 쌍 변수 식별
        lr_pairs = identify_lr_pairs(df_clean)
        print(f"Found {len(lr_pairs)} L/R variable pairs")
        
        if len(lr_pairs) == 0:
            print("No L/R pairs found for symmetry analysis")
            continue
        
        # 1. 좌우 산점도 (y=x 대칭선 포함)
        create_lr_scatter_plots(df_clean, lr_pairs, dataset_name)
        
        # 2. 대칭성 지수 분포 
        create_symmetry_distribution_plots(df_clean, lr_pairs, dataset_name)
        
        # 3. 속도별 대칭성 분석
        analyze_symmetry_by_velocity(df_clean, lr_pairs, dataset_name)
        
        # 4. 전체 대칭성 지수 계산 및 저장
        symmetry_indices = calculate_symmetry_indices(df_clean, lr_pairs)
        if not symmetry_indices.empty:
            csv_path = os.path.join(RESULTS_DIR, f'{dataset_name}_detailed_symmetry_indices.csv')
            symmetry_indices.to_csv(csv_path, index=False)
            print(f"Detailed symmetry indices saved: {csv_path}")
    
    # 결과 요약
    result_files = [f for f in os.listdir(RESULTS_DIR) 
                   if 'symmetry' in f.lower() or 'lr_scatter' in f.lower()]
    result_files.sort()
    
    print(f"\n{'='*70}")
    print("SYMMETRY ANALYSIS COMPLETED")
    print(f"{'='*70}")
    print(f"Generated files:")
    for file in result_files:
        print(f"  - {file}")

if __name__ == "__main__":
    main()