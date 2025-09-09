#!/usr/bin/env python3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
import os
warnings.filterwarnings('ignore')

# 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['axes.unicode_minus'] = False

# 색상 팔레트 정의
COLOR_PALETTES = {
    'warm': ["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"],
    'cool': ["#bee9e8", "#62b6cb", "#1b4965", "#cae9ff", "#5fa8d3"], 
    'soft': ["#cdb4db", "#ffc8dd", "#ffafcc", "#bde0fe", "#a2d2ff"]
}

# 결과 저장 디렉토리 설정
RESULTS_DIR = "results/velocity_stats"
os.makedirs(RESULTS_DIR, exist_ok=True)

def load_velocity_bin_summary():
    """velocity_bin_summary.csv 파일 로드"""
    print("Loading velocity bin summary data...")
    
    try:
        file_path = os.path.join(RESULTS_DIR, 'velocity_bin_summary.csv')
        if not os.path.exists(file_path):
            print(f"Error: {file_path} not found!")
            print("Please run gait_velocity_statistics_table.py first to generate the summary file.")
            return None
            
        df = pd.read_csv(file_path)
        print(f"Summary data loaded: {len(df)} velocity bins")
        return df
    except Exception as e:
        print(f"Error loading summary data: {e}")
        return None

def create_velocity_distribution_histogram(df):
    """속도 구간별 샘플 분포 히스토그램 생성"""
    print("\nCreating velocity distribution histogram...")
    
    # velocity_bin을 숫자 순서대로 정렬
    def extract_start_velocity(velocity_bin):
        """velocity_bin에서 시작 속도 추출 (예: "100-110" -> 100)"""
        return int(velocity_bin.split('-')[0])
    
    # 시작 속도 기준으로 정렬
    df_sorted = df.copy()
    df_sorted['start_velocity'] = df_sorted['velocity_bin'].apply(extract_start_velocity)
    df_sorted = df_sorted.sort_values('start_velocity')
    
    # 데이터 준비
    velocity_bins = df_sorted['velocity_bin'].values
    sample_counts = df_sorted['Total_Samples'].values
    
    print(f"Velocity bins: {len(velocity_bins)}")
    print(f"Total samples across all bins: {sample_counts.sum():,}")
    
    # 플롯 생성
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # 바 차트 생성 (warm 팔레트의 첫 번째 색상 사용)
    bars = ax.bar(range(len(velocity_bins)), sample_counts, 
                  color=COLOR_PALETTES['warm'][0], alpha=0.8, 
                  edgecolor='black', linewidth=0.5)
    
    # 각 바 위에 샘플 수 표시 (비스듬한 각도)
    for i, (bar, count) in enumerate(zip(bars, sample_counts)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + max(sample_counts)*0.01,
                f'{count:,}', ha='center', va='bottom', 
                rotation=45, fontsize=10, fontweight='bold')
    
    # 축 설정
    ax.set_xlabel('Velocity Bins (cm/s)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Number of Samples', fontsize=14, fontweight='bold')
    ax.set_title('GAITRite Dataset: Sample Distribution by Velocity Bins\n(10 cm/s intervals)', 
                 fontsize=16, fontweight='bold', pad=20)
    
    # X축 레이블 설정 (45도 회전)
    ax.set_xticks(range(len(velocity_bins)))
    ax.set_xticklabels(velocity_bins, rotation=45, ha='right')
    
    # Y축 포맷팅 (천단위 콤마)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x):,}'))
    
    # 그리드 추가 (Y축만)
    ax.grid(True, axis='y', alpha=0.3, linestyle='-', linewidth=0.5)
    ax.set_axisbelow(True)
    
    # 여백 조정
    plt.tight_layout()
    
    # 통계 정보 텍스트 박스 추가
    stats_text = f'Total Samples: {sample_counts.sum():,}\n'
    stats_text += f'Velocity Bins: {len(velocity_bins)}\n'
    stats_text += f'Max Bin Size: {sample_counts.max():,}\n'
    stats_text += f'Min Bin Size: {sample_counts.min():,}'
    
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
            verticalalignment='top', bbox=dict(boxstyle='round', 
            facecolor='white', alpha=0.8), fontsize=10)
    
    # 파일 저장
    filename = 'velocity_distribution_histogram.png'
    filepath = os.path.join(RESULTS_DIR, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    
    print(f"Histogram saved: {filename}")
    return filepath

def print_summary_statistics(df):
    """요약 통계 출력"""
    print(f"\n{'='*60}")
    print("VELOCITY DISTRIBUTION SUMMARY")
    print(f"{'='*60}")
    
    sample_counts = df['Total_Samples'].values
    
    print(f"Total velocity bins: {len(df)}")
    print(f"Total samples: {sample_counts.sum():,}")
    print(f"Average samples per bin: {sample_counts.mean():.0f}")
    print(f"Standard deviation: {sample_counts.std():.0f}")
    print(f"Min samples in bin: {sample_counts.min():,}")
    print(f"Max samples in bin: {sample_counts.max():,}")
    
    print(f"\nTop 5 velocity bins by sample count:")
    print("-" * 40)
    top_bins = df.nlargest(5, 'Total_Samples')
    for _, row in top_bins.iterrows():
        print(f"{row['velocity_bin']}: {row['Total_Samples']:,} samples")
    
    print(f"\nBottom 5 velocity bins by sample count:")
    print("-" * 40)
    bottom_bins = df.nsmallest(5, 'Total_Samples')
    for _, row in bottom_bins.iterrows():
        print(f"{row['velocity_bin']}: {row['Total_Samples']:,} samples")

def main():
    """메인 함수"""
    print("Starting GAITRite Velocity Statistics Visualization")
    print("=" * 60)
    
    # 1. 데이터 로드
    df = load_velocity_bin_summary()
    if df is None:
        return
    
    # 2. 히스토그램 생성
    histogram_file = create_velocity_distribution_histogram(df)
    
    # 3. 요약 통계 출력
    print_summary_statistics(df)
    
    print(f"\n{'='*60}")
    print("VISUALIZATION COMPLETED")
    print(f"{'='*60}")
    print(f"Generated file: {os.path.basename(histogram_file)}")
    print(f"Location: {RESULTS_DIR}/")

if __name__ == "__main__":
    main()