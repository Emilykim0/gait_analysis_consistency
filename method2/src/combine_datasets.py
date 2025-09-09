#!/usr/bin/env python3
import pandas as pd
from pathlib import Path
import os

def combine_csv_files():
    """8개 *_convert 폴더의 동일한 CSV 파일들을 통합"""
    
    # 기본 경로 설정
    base_dir = Path("mdb/exports")
    output_dir = Path("combined_data")
    output_dir.mkdir(exist_ok=True)
    
    # _convert 폴더들 찾기
    convert_folders = [d for d in base_dir.iterdir() 
                      if d.is_dir() and d.name.endswith('_convert')]
    
    print(f"Found {len(convert_folders)} convert folders:")
    for folder in sorted(convert_folders):
        print(f"  - {folder.name}")
    print()
    
    # 통합할 CSV 파일들 찾기 (첫 번째 폴더를 기준으로)
    first_folder = sorted(convert_folders)[0]
    csv_files = [f for f in first_folder.iterdir() if f.suffix == '.csv']
    csv_names = [f.name for f in csv_files]
    
    print(f"Found {len(csv_names)} CSV files to combine:")
    for name in sorted(csv_names):
        print(f"  - {name}")
    print()
    
    # 각 CSV 파일별로 통합 수행
    summary_stats = {}
    
    for csv_name in sorted(csv_names):
        print(f"Combining {csv_name}...")
        combined_dfs = []
        folder_stats = {}
        
        for folder in sorted(convert_folders):
            csv_path = folder / csv_name
            
            if csv_path.exists():
                try:
                    # CSV 읽기
                    df = pd.read_csv(csv_path)
                    
                    # source_folder 컬럼 추가
                    df['source_folder'] = folder.name
                    
                    combined_dfs.append(df)
                    folder_stats[folder.name] = len(df)
                    print(f"  - {folder.name}: {len(df)} rows")
                    
                except Exception as e:
                    print(f"  - {folder.name}: Error reading file - {e}")
                    folder_stats[folder.name] = 0
            else:
                print(f"  - {folder.name}: File not found")
                folder_stats[folder.name] = 0
        
        # 데이터프레임 합치기
        if combined_dfs:
            combined_df = pd.concat(combined_dfs, ignore_index=True)
            
            # 통합 파일 저장
            output_name = csv_name.replace('.csv', '_combined.csv')
            output_path = output_dir / output_name
            combined_df.to_csv(output_path, index=False)
            
            total_rows = len(combined_df)
            print(f"  ✓ Saved {output_name}: {total_rows} total rows")
            
            # 통계 저장
            summary_stats[csv_name] = {
                'total_rows': total_rows,
                'folders_contributed': sum(1 for count in folder_stats.values() if count > 0),
                'folder_breakdown': folder_stats
            }
        else:
            print(f"  ✗ No data found for {csv_name}")
            summary_stats[csv_name] = {
                'total_rows': 0,
                'folders_contributed': 0,
                'folder_breakdown': folder_stats
            }
        
        print()
    
    # 전체 요약 출력
    print("=" * 60)
    print("COMBINATION SUMMARY")
    print("=" * 60)
    
    for csv_name, stats in summary_stats.items():
        output_name = csv_name.replace('.csv', '_combined.csv')
        print(f"\n{output_name}:")
        print(f"  Total rows: {stats['total_rows']:,}")
        print(f"  Folders contributed: {stats['folders_contributed']}/8")
        
        if stats['total_rows'] > 0:
            print("  Breakdown by folder:")
            for folder_name, count in stats['folder_breakdown'].items():
                if count > 0:
                    percentage = (count / stats['total_rows']) * 100
                    print(f"    {folder_name}: {count:,} rows ({percentage:.1f}%)")
    
    print(f"\n✓ All combined files saved to: {output_dir}")
    print(f"✓ Total files created: {len([s for s in summary_stats.values() if s['total_rows'] > 0])}")

if __name__ == "__main__":
    combine_csv_files()