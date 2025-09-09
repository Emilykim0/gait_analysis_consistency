#!/usr/bin/env python3
import pandas as pd
import numpy as np
import warnings
import os
warnings.filterwarnings('ignore')

# 결과 저장 디렉토리 설정
RESULTS_DIR = "results/velocity_stats"
os.makedirs(RESULTS_DIR, exist_ok=True)

def load_gaitrite_data():
    """GAITRite 데이터 로드"""
    print("Loading GAITRite dataset for velocity statistics analysis...")
    
    try:
        file_path = "../exports/combined_data/GAITRite_combined.csv"
        df = pd.read_csv(file_path)
        print(f"GAITRite data loaded: {len(df):,} rows, {len(df.columns)} columns")
        return df
    except Exception as e:
        print(f"Error loading GAITRite data: {e}")
        return None

def remove_outliers_and_clean(df):
    """이상치 제거 및 데이터 정제"""
    print("\nCleaning data and removing outliers...")
    
    df_clean = df.copy()
    initial_count = len(df_clean)
    
    # 생리학적으로 불가능한 값들 제거
    if 'Velocity' in df_clean.columns:
        df_clean = df_clean[(df_clean['Velocity'] >= 0) & (df_clean['Velocity'] <= 200)]
    
    if 'FAP' in df_clean.columns:
        df_clean = df_clean[(df_clean['FAP'] > 0) & (df_clean['FAP'] <= 100)]
    
    # Step/Stride 시간 정상 범위
    for col in ['Step_Time_L', 'Step_Time_R', 'Cycle_Time_L', 'Cycle_Time_R']:
        if col in df_clean.columns:
            df_clean = df_clean[(df_clean[col] >= 0.2) & (df_clean[col] <= 3.0)]
    
    # Length 정상 범위
    for col in ['Step_Len_L', 'Step_Len_R', 'Stride_Len_L', 'Stride_Len_R']:
        if col in df_clean.columns:
            df_clean = df_clean[(df_clean[col] >= 20) & (df_clean[col] <= 200)]
    
    # Cadence 정상 범위
    if 'Cadence' in df_clean.columns:
        df_clean = df_clean[(df_clean['Cadence'] >= 30) & (df_clean['Cadence'] <= 200)]
    
    # Percentage 변수들 정상 범위
    for col in df_clean.columns:
        if any(keyword in col for keyword in ['Perc', 'Support']):
            df_clean = df_clean[(df_clean[col] >= 0) & (df_clean[col] <= 100)]
    
    removed_count = initial_count - len(df_clean)
    removal_rate = (removed_count / initial_count) * 100
    
    print(f"Outliers removed: {removed_count:,} rows ({removal_rate:.1f}%)")
    print(f"Clean data: {len(df_clean):,} rows")
    
    return df_clean

def filter_numeric_columns(df):
    """숫자형 컬럼만 필터링 (카테고리컬, object 형 제외)"""
    print("\nFiltering numeric columns for statistics calculation...")
    
    # 제외할 컬럼들 (메타데이터, 식별자, 텍스트)
    exclude_cols = [
        # 식별자
        'id', 'ID', 'Pt_id', 'PT_id', 'Gait_id', 'Gait_Id', 'TestSetId', 'PassNo',
        
        # 메타데이터/텍스트/바이너리
        'Blob', 'Blob1', 'Comments', 'Reference', 'VideoFile', 'User', 'Time',
        'AudioFile', 'SftwVers', 'Triggers', 'Video', 'Audio', 'source_folder',
        'StartTime', 'StopTime', 'StartPt', 'StopPt', 'Event', 'RealFoot',
        'GrpId', 'Item', 'ObsType', 'Description', 'ShortDesc', 'ShapeType',
        'Required', 'BeepType', 'Yarray',
        
        # 기타 비분석 변수들
        'RepFtLeft', 'RepFtRght', 'Amb_Dev', 'Amb_Aid', 'NumPass'
    ]
    
    # 관찰 변수들 (ObsGait)
    obs_cols = [col for col in df.columns if col.startswith('Obs')]
    exclude_cols.extend(obs_cols)
    
    # 숫자형 컬럼만 선택
    numeric_cols = []
    excluded_count = 0
    
    for col in df.columns:
        # 제외할 컬럼인지 확인
        if col in exclude_cols:
            excluded_count += 1
            continue
        
        # 숫자형인지 확인
        if df[col].dtype in ['int64', 'float64', 'int32', 'float32']:
            # 너무 적은 unique 값을 가진 것은 제외 (카테고리컬로 간주)
            if df[col].nunique() > 2:
                numeric_cols.append(col)
            else:
                excluded_count += 1
        else:
            excluded_count += 1
    
    print(f"Excluded columns: {excluded_count}")
    print(f"Included numeric columns: {len(numeric_cols)}")
    
    return numeric_cols

def create_velocity_bins(df, bin_width=10):
    """Velocity 구간 생성 (10cm/s 단위)"""
    print(f"\nCreating velocity bins with {bin_width} cm/s width...")
    
    if 'Velocity' not in df.columns:
        print("Error: Velocity column not found")
        return df, []
    
    df = df.copy()
    
    # Velocity 범위 확인
    min_vel = df['Velocity'].min()
    max_vel = df['Velocity'].max()
    print(f"Velocity range: {min_vel:.1f} - {max_vel:.1f} cm/s")
    
    # 구간 생성 (0부터 시작하여 10씩 증가)
    bins = list(range(0, int(max_vel) + bin_width, bin_width))
    if bins[-1] < max_vel:
        bins.append(bins[-1] + bin_width)
    
    # 구간 라벨 생성
    bin_labels = []
    for i in range(len(bins)-1):
        bin_labels.append(f"{bins[i]}-{bins[i+1]}")
    
    # 구간 할당
    df['velocity_bin'] = pd.cut(df['Velocity'], bins=bins, labels=bin_labels, include_lowest=True)
    
    print(f"Created {len(bin_labels)} velocity bins:")
    bin_counts = df['velocity_bin'].value_counts().sort_index()
    for bin_label, count in bin_counts.items():
        if count > 0:
            print(f"  {bin_label}: {count:,} samples")
    
    return df, bin_labels

def calculate_statistics_by_velocity_bin(df, numeric_cols, min_samples=10):
    """Velocity 구간별 통계값 계산"""
    print(f"\nCalculating statistics for {len(numeric_cols)} numeric variables by velocity bins...")
    print(f"Minimum samples per bin: {min_samples}")
    
    # 결과 저장용 리스트
    statistics_data = []
    
    # 각 속도 구간별로 처리
    for velocity_bin in df['velocity_bin'].cat.categories:
        bin_data = df[df['velocity_bin'] == velocity_bin]
        
        # 최소 샘플 수 체크
        if len(bin_data) < min_samples:
            print(f"Skipping {velocity_bin}: too few samples ({len(bin_data)})")
            continue
        
        print(f"Processing {velocity_bin}: {len(bin_data):,} samples")
        
        # 각 변수별 통계값 계산
        for col in numeric_cols:
            col_data = bin_data[col].dropna()
            
            if len(col_data) < min_samples:
                continue
            
            # 기본 통계값 계산
            stats = {
                'velocity_bin': velocity_bin,
                'variable': col,
                'count': len(col_data),
                'missing': len(bin_data) - len(col_data),
                'missing_percent': round((len(bin_data) - len(col_data)) / len(bin_data) * 100, 2),
                'mean': round(col_data.mean(), 4),
                'std': round(col_data.std(), 4),
                'var': round(col_data.var(), 4),
                'min': round(col_data.min(), 4),
                'q25': round(col_data.quantile(0.25), 4),
                'median': round(col_data.median(), 4),
                'q75': round(col_data.quantile(0.75), 4),
                'max': round(col_data.max(), 4),
                'range': round(col_data.max() - col_data.min(), 4),
                'iqr': round(col_data.quantile(0.75) - col_data.quantile(0.25), 4),
                'cv': round((col_data.std() / col_data.mean()) * 100, 4) if col_data.mean() != 0 else np.nan,
                'skewness': round(col_data.skew(), 4),
                'kurtosis': round(col_data.kurtosis(), 4)
            }
            
            statistics_data.append(stats)
    
    return pd.DataFrame(statistics_data)

def create_summary_tables(stats_df):
    """요약 테이블 생성"""
    print("\nCreating summary tables...")
    
    # 1. Velocity 구간별 변수 개수 요약
    bin_summary = stats_df.groupby('velocity_bin').agg({
        'variable': 'count',
        'count': ['sum', 'mean'],
        'missing_percent': 'mean'
    }).round(2)
    
    bin_summary.columns = ['Variables_Count', 'Total_Samples', 'Avg_Samples_Per_Var', 'Avg_Missing_Percent']
    bin_summary = bin_summary.reset_index()
    
    # 2. 변수별 속도 구간 개수 요약
    var_summary = stats_df.groupby('variable').agg({
        'velocity_bin': 'count',
        'count': ['sum', 'mean'],
        'mean': ['mean', 'std'],
        'std': ['mean', 'std']
    }).round(4)
    
    var_summary.columns = ['Velocity_Bins_Count', 'Total_Samples', 'Avg_Samples_Per_Bin', 
                          'Mean_of_Means', 'Std_of_Means', 'Mean_of_Stds', 'Std_of_Stds']
    var_summary = var_summary.reset_index()
    
    return bin_summary, var_summary

def save_results(stats_df, bin_summary, var_summary):
    """결과 저장"""
    print(f"\nSaving results...")
    
    # 1. 전체 통계 테이블
    main_file = os.path.join(RESULTS_DIR, 'velocity_bin_statistics_detailed.csv')
    stats_df.to_csv(main_file, index=False)
    print(f"Main statistics table saved: velocity_bin_statistics_detailed.csv")
    
    # 2. Velocity 구간별 요약
    bin_summary_file = os.path.join(RESULTS_DIR, 'velocity_bin_summary.csv')
    bin_summary.to_csv(bin_summary_file, index=False)
    print(f"Velocity bin summary saved: velocity_bin_summary.csv")
    
    # 3. 변수별 요약
    var_summary_file = os.path.join(RESULTS_DIR, 'variable_summary_by_velocity.csv')
    var_summary.to_csv(var_summary_file, index=False)
    print(f"Variable summary saved: variable_summary_by_velocity.csv")
    
    # 4. 피벗 테이블 (평균값) - 변수 x 속도구간
    pivot_mean = stats_df.pivot(index='variable', columns='velocity_bin', values='mean')
    pivot_mean_file = os.path.join(RESULTS_DIR, 'velocity_bin_means_pivot.csv')
    pivot_mean.to_csv(pivot_mean_file)
    print(f"Pivot table (means) saved: velocity_bin_means_pivot.csv")
    
    # 5. 피벗 테이블 (표준편차) - 변수 x 속도구간
    pivot_std = stats_df.pivot(index='variable', columns='velocity_bin', values='std')
    pivot_std_file = os.path.join(RESULTS_DIR, 'velocity_bin_stds_pivot.csv')
    pivot_std.to_csv(pivot_std_file)
    print(f"Pivot table (stds) saved: velocity_bin_stds_pivot.csv")
    
    return {
        'main': main_file,
        'bin_summary': bin_summary_file,
        'var_summary': var_summary_file,
        'pivot_mean': pivot_mean_file,
        'pivot_std': pivot_std_file
    }

def print_sample_results(stats_df, n_samples=10):
    """샘플 결과 출력"""
    print(f"\nSample results (first {n_samples} rows):")
    print("=" * 120)
    
    sample_df = stats_df.head(n_samples)[['velocity_bin', 'variable', 'count', 'mean', 'std', 'min', 'max']]
    print(sample_df.to_string(index=False))
    
    print(f"\nTotal statistics records: {len(stats_df):,}")
    print(f"Unique velocity bins: {stats_df['velocity_bin'].nunique()}")
    print(f"Unique variables: {stats_df['variable'].nunique()}")

def main():
    """메인 분석 함수"""
    print("Starting GAITRite Velocity Bin Statistics Analysis")
    print("=" * 70)
    
    # 1. 데이터 로드
    df = load_gaitrite_data()
    if df is None:
        return
    
    # 2. 데이터 정제
    df_clean = remove_outliers_and_clean(df)
    
    # 3. 숫자형 컬럼 필터링
    numeric_cols = filter_numeric_columns(df_clean)
    
    # 4. Velocity 구간 생성 (10cm/s 단위)
    df_binned, bin_labels = create_velocity_bins(df_clean, bin_width=10)
    
    if len(bin_labels) == 0:
        print("Error: Failed to create velocity bins")
        return
    
    # 5. 구간별 통계값 계산
    stats_df = calculate_statistics_by_velocity_bin(df_binned, numeric_cols, min_samples=10)
    
    if len(stats_df) == 0:
        print("Error: No statistics calculated")
        return
    
    # 6. 요약 테이블 생성
    bin_summary, var_summary = create_summary_tables(stats_df)
    
    # 7. 결과 저장
    saved_files = save_results(stats_df, bin_summary, var_summary)
    
    # 8. 샘플 결과 출력
    print_sample_results(stats_df)
    
    print(f"\n{'='*70}")
    print("VELOCITY BIN STATISTICS ANALYSIS COMPLETED")
    print(f"{'='*70}")
    
    print(f"\nSUMMARY:")
    print(f"  - Original data: {len(df):,} rows")
    print(f"  - Clean data: {len(df_clean):,} rows")
    print(f"  - Numeric variables: {len(numeric_cols)}")
    print(f"  - Velocity bins created: {len(bin_labels)}")
    print(f"  - Statistics records: {len(stats_df):,}")
    
    print(f"\nFILES GENERATED:")
    for file_type, file_path in saved_files.items():
        print(f"  - {file_type}: {os.path.basename(file_path)}")
    
    print(f"\n📊 USE CASES:")
    print(f"  - velocity_bin_statistics_detailed.csv: Complete statistics for all variables by velocity bins")
    print(f"  - velocity_bin_means_pivot.csv: Quick lookup table for expected means by velocity")
    print(f"  - velocity_bin_stds_pivot.csv: Expected standard deviations by velocity")
    print(f"  - Perfect for validating deep learning model outputs against velocity-based expectations")

if __name__ == "__main__":
    main()