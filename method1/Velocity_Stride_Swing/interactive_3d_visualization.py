import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation
import koreanize_matplotlib
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
import os
import argparse
from datetime import datetime

# 독립 실행용 데이터 처리기 (import 문제 방지)
class SimpleGaitDataProcessor:
    """단순화된 보행 데이터 처리기"""
    
    def __init__(self, csv_path, test_list_path):
        self.csv_path = csv_path
        self.test_list_path = test_list_path
        self.split_data = {}
        
    def load_and_split(self):
        """데이터 로드 및 분할"""
        if not os.path.exists(self.csv_path):
            print(f"오류: CSV 파일 없음: {self.csv_path}")
            return False
        
        try:
            df = pd.read_csv(self.csv_path, low_memory=False)
            
            # 필수 컬럼 확인
            required_cols = ["Velocity", "Stride_Len_L", "Stride_Len_R", "Swing_Perc_L", "Swing_Perc_R"]
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                print(f"오류: 필수 컬럼 누락: {missing_cols}")
                return False
            
            # Video_Id 생성 (있으면)
            if "VideoFile" in df.columns:
                df["Video_Id"] = df["VideoFile"].astype(str).apply(lambda x: x.split("/")[-1].replace(".avi", ""))
            
            # 데이터 정리
            clean_df = df[required_cols].dropna()
            
            # 이상치 제거 (1%, 99% 분위수 기준)
            for col in required_cols:
                Q1 = clean_df[col].quantile(0.01)
                Q3 = clean_df[col].quantile(0.99)
                clean_df = clean_df[(clean_df[col] >= Q1) & (clean_df[col] <= Q3)]
            
            # Train/Valid/Test 분할
            train_df, test_df = train_test_split(clean_df, test_size=0.2, random_state=42)
            train_df, valid_df = train_test_split(train_df, test_size=0.25, random_state=42)
            
            self.split_data = {
                'train': train_df.reset_index(drop=True),
                'valid': valid_df.reset_index(drop=True),
                'test': test_df.reset_index(drop=True)
            }
            
            print(f"데이터 로드 완료 | Train: {len(train_df)}, Valid: {len(valid_df)}, Test: {len(test_df)}")
            return True
            
        except Exception as e:
            print(f"데이터 로드 오류: {e}")
            return False
    
    def get_clean_data(self, dataset):
        """지정된 데이터셋 반환"""
        return self.split_data.get(dataset, pd.DataFrame())

class Interactive3DVisualizer:
    """인터랙티브 3차원 보행 관계 시각화기"""
    
    def __init__(self, csv_path="../gaitrite_full_dataset.csv", test_list_path="../test_vids.txt"):
        self.csv_path = csv_path
        self.test_list_path = test_list_path
        self.run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = f"interactive_3d_{self.run_ts}"
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 색상 팔레트
        self.COLOR_PALETTES = {
            'warm': ["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"],
            'cool': ["#bee9e8", "#62b6cb", "#1b4965", "#cae9ff", "#5fa8d3"], 
            'soft': ["#cdb4db", "#ffc8dd", "#ffafcc", "#bde0fe", "#a2d2ff"]
        }
        
        # 속도 구간 (기존 분석 결과 반영)
        self.velocity_zones = {
            'low': {'min': 0, 'max': 46, 'name': '저속구간', 'model': 'Poly3'},
            'medium': {'min': 46, 'max': 100, 'name': '중속구간', 'model': 'Poly3'},
            'high': {'min': 100, 'max': 1000, 'name': '고속구간', 'model': 'Poly3'}
        }
        
        self.data = None
        self.split_data = {}
        
    def load_data_standalone(self):
        """독립 실행용 데이터 로드"""
        if not os.path.exists(self.csv_path):
            print(f"오류: CSV 파일 없음: {self.csv_path}")
            return False
        
        try:
            df = pd.read_csv(self.csv_path, low_memory=False)
            
            # 필수 컬럼 확인
            required_cols = ["Velocity", "Stride_Len_L", "Stride_Len_R", "Swing_Perc_L", "Swing_Perc_R"]
            if "VideoFile" in df.columns:
                df["Video_Id"] = df["VideoFile"].astype(str).apply(lambda x: x.split("/")[-1].replace(".avi", ""))
                required_cols.append("Video_Id")
            
            missing_cols = [col for col in required_cols[:-1] if col not in df.columns]  # Video_Id 제외
            if missing_cols:
                print(f"오류: 필수 컬럼 누락: {missing_cols}")
                return False
            
            # 데이터 정리
            clean_df = df[required_cols].dropna()
            
            # 이상치 제거
            for col in required_cols[:-1]:  # Video_Id 제외
                if col in clean_df.columns:
                    Q1 = clean_df[col].quantile(0.01)
                    Q3 = clean_df[col].quantile(0.99)
                    clean_df = clean_df[(clean_df[col] >= Q1) & (clean_df[col] <= Q3)]
            
            # Test 세트 분할
            if os.path.exists(self.test_list_path) and "Video_Id" in clean_df.columns:
                with open(self.test_list_path, "r") as f:
                    test_ids = [line.strip() for line in f if line.strip()]
                
                test_df = clean_df[clean_df["Video_Id"].isin(test_ids)]
                train_valid_df = clean_df[~clean_df["Video_Id"].isin(test_ids)]
                
                if len(test_df) > 0 and len(train_valid_df) > 0:
                    train_df, valid_df = train_test_split(train_valid_df, test_size=0.2, random_state=42)
                else:
                    train_df, test_df = train_test_split(clean_df, test_size=0.2, random_state=42)
                    train_df, valid_df = train_test_split(train_df, test_size=0.25, random_state=42)
            else:
                train_df, test_df = train_test_split(clean_df, test_size=0.2, random_state=42)
                train_df, valid_df = train_test_split(train_df, test_size=0.25, random_state=42)
            
            self.split_data = {
                'train': train_df.reset_index(drop=True),
                'valid': valid_df.reset_index(drop=True),
                'test': test_df.reset_index(drop=True)
            }
            
            print(f"데이터 로드 완료 | Train: {len(train_df)}, Valid: {len(valid_df)}, Test: {len(test_df)}")
            return True
            
        except Exception as e:
            print(f"데이터 로드 오류: {e}")
            return False
    
    def create_rotating_3d_gif(self, x_var, y_var, z_var='Velocity', dataset='test', 
                              palette='warm', rotation_frames=36):
        """회전하는 3D 시각화 GIF 생성"""
        
        if dataset not in self.split_data:
            print(f"오류: {dataset} 데이터셋 없음")
            return None
        
        data = self.split_data[dataset]
        colors = self.COLOR_PALETTES[palette]
        
        # 데이터 추출
        x = data[x_var].values
        y = data[y_var].values
        z = data[z_var].values
        
        # 속도 구간별 색상 분류 (46, 100 경계)
        velocity_bins = pd.cut(z, bins=[0, 46, 100, np.inf], labels=['low', 'medium', 'high'])
        
        # 그림 설정
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection='3d')
        
        def animate(frame):
            ax.clear()
            
            # 회전 각도 계산 (Z축 고정, X-Y 평면 회전)
            azim = frame * (360 / rotation_frames)
            
            # 구간별 색상으로 산점도
            unique_zones = velocity_bins.dropna().unique()
            for i, zone in enumerate(unique_zones):
                mask = velocity_bins == zone
                if mask.sum() > 0:
                    ax.scatter(x[mask], y[mask], z[mask], 
                             c=colors[i % len(colors)], alpha=0.7, s=20, label=str(zone))
            
            # 3D 추세면 그리기 (Poly3 사용)
            try:
                X_surf, Y_surf, Z_surf = self.fit_3d_surface_poly3(data, x_var, y_var, z_var)
                ax.plot_surface(X_surf, Y_surf, Z_surf, alpha=0.3, color='red')
            except Exception as e:
                pass  # 추세면 그리기 실패해도 계속 진행
            
            # 축 설정
            ax.set_xlabel(f'{x_var.replace("_", " ")} (cm)', fontweight='bold')
            ax.set_ylabel(f'{y_var.replace("_", " ")} (%)', fontweight='bold')
            ax.set_zlabel(f'{z_var} (cm/s)', fontweight='bold')
            
            ax.set_title(f'회전 3D 분석: {x_var} vs {y_var} vs {z_var}\n({dataset.upper()} data, Frame {frame+1}/{rotation_frames})', 
                        fontweight='bold')
            
            # 시점 설정 (Z축 고정, X-Y 회전)
            ax.view_init(elev=20, azim=azim)
            
            # 범례는 마지막 프레임에만
            if frame == rotation_frames - 1:
                ax.legend(bbox_to_anchor=(1.15, 1), loc='upper left')
        
        # 애니메이션 생성
        print(f"회전 3D GIF 생성 중... (총 {rotation_frames}프레임)")
        anim = animation.FuncAnimation(fig, animate, frames=rotation_frames, 
                                     interval=200, repeat=True)
        
        # GIF 저장 (pillow 문제 시 정적 이미지로 대체)
        gif_path = os.path.join(self.output_dir, f'rotating_3d_{x_var}_{y_var}_{dataset}_{self.run_ts}.gif')
        try:
            anim.save(gif_path, writer='pillow', fps=5)
            print(f"회전 3D GIF 저장: {gif_path}")
        except Exception as e:
            print(f"GIF 저장 실패: {e}")
            print("정적 이미지로 대체 저장 중...")
            
            # 대안: 4개 각도의 정적 이미지들 저장
            key_frames = [0, rotation_frames//4, rotation_frames//2, 3*rotation_frames//4]
            for i, frame in enumerate(key_frames):
                animate(frame)
                static_path = os.path.join(self.output_dir, f'3d_view_{i*90}deg_{x_var}_{y_var}_{self.run_ts}.png')
                plt.savefig(static_path, dpi=300, bbox_inches='tight')
                print(f"정적 3D 이미지 저장: {static_path}")
        
        plt.close()
        return gif_path if 'gif_path' in locals() else None
    
    def fit_3d_surface_poly3(self, data, x_var, y_var, z_var):
        """3차 다항식으로 3D 곡면 피팅"""
        x = data[x_var].values
        y = data[y_var].values
        z = data[z_var].values
        
        # 3차 다항식 특성 생성
        poly = PolynomialFeatures(degree=3)
        X_features = np.column_stack([x, y])
        X_poly = poly.fit_transform(X_features)
        
        # 정규화 및 회귀 모델
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_poly)
        
        model = LinearRegression()
        model.fit(X_scaled, z)
        
        # 곡면용 메쉬그리드
        x_range = np.linspace(x.min(), x.max(), 20)
        y_range = np.linspace(y.min(), y.max(), 20)
        XX, YY = np.meshgrid(x_range, y_range)
        
        # 메쉬를 3차 다항식으로 변환
        mesh_features = np.column_stack([XX.ravel(), YY.ravel()])
        mesh_poly = poly.transform(mesh_features)
        mesh_scaled = scaler.transform(mesh_poly)
        
        # 예측값 계산 및 형태 복원
        ZZ = model.predict(mesh_scaled).reshape(XX.shape)
        
        return XX, YY, ZZ
    
    def create_multi_angle_views(self, x_var, y_var, z_var='Velocity', dataset='test', 
                               palette='warm', angles=None):
        """다중 각도 3D 뷰 생성"""
        
        if angles is None:
            angles = [0, 45, 90, 135, 180, 225, 270, 315]  # 8방향
        
        data = self.split_data[dataset]
        colors = self.COLOR_PALETTES[palette]
        
        # 2x4 subplot으로 8개 각도
        fig, axes = plt.subplots(2, 4, figsize=(20, 10), subplot_kw={'projection': '3d'})
        axes = axes.flatten()
        
        # 데이터 추출
        x = data[x_var].values
        y = data[y_var].values
        z = data[z_var].values
        
        # 속도 구간별 분류
        velocity_zones = pd.cut(z, bins=3, labels=['저속', '중속', '고속'])
        
        for i, angle in enumerate(angles):
            ax = axes[i]
            
            # 구간별 색상으로 산점도
            for j, zone in enumerate(velocity_zones.cat.categories):
                if pd.notna(zone):
                    mask = velocity_zones == zone
                    if mask.sum() > 0:
                        ax.scatter(x[mask], y[mask], z[mask], 
                                 c=colors[j], alpha=0.7, s=15, label=zone)
            
            # 3D 추세면
            try:
                X_surf, Y_surf, Z_surf = self.fit_3d_surface_poly3(data, x_var, y_var, z_var)
                ax.plot_surface(X_surf, Y_surf, Z_surf, alpha=0.2, color='gray')
            except:
                pass
            
            # 축 설정
            ax.set_xlabel(f'{x_var.replace("_", " ")}', fontsize=8)
            ax.set_ylabel(f'{y_var.replace("_", " ")}', fontsize=8)
            ax.set_zlabel(f'{z_var}', fontsize=8)
            ax.set_title(f'{angle}도 뷰', fontsize=10)
            
            # 시점 설정 (elevation 고정, azimuth만 회전)
            ax.view_init(elev=20, azim=angle)
            
            if i == 0:  # 첫 번째에만 범례
                ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        
        plt.suptitle(f'다중 각도 3D 분석: {x_var} vs {y_var} vs {z_var}\n({dataset.upper()} data)', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        # 저장
        multi_angle_path = os.path.join(self.output_dir, f'multi_angle_{x_var}_{y_var}_{dataset}_{self.run_ts}.png')
        plt.savefig(multi_angle_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"다중 각도 3D 뷰 저장: {multi_angle_path}")
        return multi_angle_path
    
    def create_zone_specific_3d(self, zone_key, palette='soft'):
        """특정 구간에 대한 상세 3D 분석"""
        
        if 'test' not in self.split_data:
            print("데이터가 로드되지 않음")
            return None
        
        zone_info = self.velocity_zones[zone_key]
        colors = self.COLOR_PALETTES[palette]
        
        # 구간별 데이터 필터링
        test_data = self.split_data['test']
        zone_data = test_data[
            (test_data['Velocity'] >= zone_info['min']) & 
            (test_data['Velocity'] < zone_info['max'])
        ].copy()
        
        if len(zone_data) < 50:
            print(f"경고: {zone_info['name']} 데이터 부족 ({len(zone_data)}개)")
            return None
        
        print(f"{zone_info['name']} 3D 분석 (N={len(zone_data)})")
        
        # 4개 조합 분석
        combinations = [
            ('Stride_Len_L', 'Swing_Perc_L', '왼쪽 분석'),
            ('Stride_Len_R', 'Swing_Perc_R', '오른쪽 분석'),
            ('Stride_Len_L', 'Swing_Perc_R', '교차 분석 1'),
            ('Stride_Len_R', 'Swing_Perc_L', '교차 분석 2')
        ]
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12), subplot_kw={'projection': '3d'})
        axes = axes.flatten()
        
        for i, (x_var, y_var, title) in enumerate(combinations):
            ax = axes[i]
            
            x = zone_data[x_var].values
            y = zone_data[y_var].values
            z = zone_data['Velocity'].values
            
            # 속도값에 따른 그라디언트 색상
            scatter = ax.scatter(x, y, z, c=z, cmap='viridis', alpha=0.8, s=25)
            
            # 추세면 (해당 구간의 최적 모델 사용)
            try:
                if zone_info['model'] == 'Poly3':
                    X_surf, Y_surf, Z_surf = self.fit_3d_surface_poly3(zone_data, x_var, y_var, 'Velocity')
                    ax.plot_surface(X_surf, Y_surf, Z_surf, alpha=0.3, color=colors[i])
            except Exception as e:
                print(f"    {title} 곡면 피팅 실패: {e}")
            
            ax.set_xlabel(f'{x_var.replace("_", " ")} (cm)')
            ax.set_ylabel(f'{y_var.replace("_", " ")} (%)')
            ax.set_zlabel('Velocity (cm/s)')
            ax.set_title(f'{zone_info["name"]} - {title}')
            
            # 컬러바
            if i == 0:
                plt.colorbar(scatter, ax=ax, shrink=0.8, label='Velocity (cm/s)')
            
            ax.view_init(elev=25, azim=45)
        
        plt.suptitle(f'{zone_info["name"]} 상세 3D 분석 ({zone_info["model"]} 모델 기반)', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        # 저장
        zone_path = os.path.join(self.output_dir, f'zone_{zone_key}_3d_detail_{self.run_ts}.png')
        plt.savefig(zone_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"구간별 3D 분석 저장: {zone_path}")
        return zone_path
    
    def create_interactive_3d_widget(self, dataset='test', palette='warm'):
        """인터랙티브 3D 위젯 (Jupyter용)"""
        
        try:
            import ipywidgets as widgets
            from IPython.display import display
            
            data = self.split_data[dataset]
            
            # 위젯 설정
            x_var_widget = widgets.Dropdown(
                options=['Stride_Len_L', 'Stride_Len_R'],
                value='Stride_Len_L',
                description='X축:'
            )
            
            y_var_widget = widgets.Dropdown(
                options=['Swing_Perc_L', 'Swing_Perc_R'],
                value='Swing_Perc_L', 
                description='Y축:'
            )
            
            angle_widget = widgets.IntSlider(
                value=45,
                min=0,
                max=360,
                step=15,
                description='각도:'
            )
            
            elevation_widget = widgets.IntSlider(
                value=20,
                min=0,
                max=90,
                step=10,
                description='고각:'
            )
            
            def update_plot(x_var, y_var, azim, elev):
                plt.figure(figsize=(10, 8))
                ax = plt.axes(projection='3d')
                
                x = data[x_var].values
                y = data[y_var].values
                z = data['Velocity'].values
                
                scatter = ax.scatter(x, y, z, c=z, cmap='plasma', alpha=0.7, s=20)
                
                ax.set_xlabel(f'{x_var.replace("_", " ")} (cm)')
                ax.set_ylabel(f'{y_var.replace("_", " ")} (%)')
                ax.set_zlabel('Velocity (cm/s)')
                ax.set_title(f'인터랙티브 3D: {x_var} vs {y_var} vs Velocity')
                
                ax.view_init(elev=elev, azim=azim)
                plt.colorbar(scatter, label='Velocity (cm/s)')
                plt.show()
            
            # 위젯 연결
            widgets.interact(update_plot, 
                           x_var=x_var_widget,
                           y_var=y_var_widget, 
                           azim=angle_widget,
                           elev=elevation_widget)
            
            print("인터랙티브 위젯 생성 완료 (Jupyter 환경에서만 작동)")
            
        except ImportError:
            print("ipywidgets 없음. Jupyter 환경이 아니거나 설치가 필요함")
            
            # 대안: 다중 각도 뷰 생성
            return self.create_multi_angle_views('Stride_Len_L', 'Swing_Perc_L', 'Velocity', dataset, palette)
    
    def run_comprehensive_3d_analysis(self, palette='warm'):
        """포괄적인 3D 분석 실행"""
        print("인터랙티브 3D 보행 분석 시작")
        print("="*50)
        
        # 데이터 로드
        if IMPORT_SUCCESS:
            # 기존 GaitDataProcessor 사용
            processor = GaitDataProcessor(self.csv_path, self.test_list_path)
            if not processor.load_and_split():
                return False
            self.split_data = {
                'train': processor.get_clean_data('train'),
                'valid': processor.get_clean_data('valid'),
                'test': processor.get_clean_data('test')
            }
        else:
            # 독립 실행
            if not self.load_data_standalone():
                return False
        
        # 1. 회전 GIF 생성 (주요 관계들)
        print("\n1. 회전 3D GIF 생성 중...")
        
        main_relationships = [
            ('Stride_Len_L', 'Swing_Perc_L', 'Velocity'),
            ('Stride_Len_R', 'Swing_Perc_R', 'Velocity'),
        ]
        
        for x_var, y_var, z_var in main_relationships:
            self.create_rotating_3d_gif(x_var, y_var, z_var, 'test', palette, 24)
        
        # 2. 다중 각도 정적 뷰
        print("\n2. 다중 각도 뷰 생성 중...")
        self.create_multi_angle_views('Stride_Len_L', 'Swing_Perc_L', 'Velocity', 'test', palette)
        self.create_multi_angle_views('Stride_Len_R', 'Swing_Perc_R', 'Velocity', 'test', palette)
        
        # 3. 구간별 상세 3D 분석
        print("\n3. 구간별 3D 분석 중...")
        for zone_key in ['low', 'medium', 'high']:
            self.create_zone_specific_3d(zone_key, palette)
        
        # 4. 종합 비교 3D
        print("\n4. 종합 비교 3D 생성 중...")
        self.create_comparison_3d_plot(palette)
        
        print(f"\n인터랙티브 3D 분석 완료!")
        print(f"출력 디렉토리: {self.output_dir}")
        
        return True
    
    def create_comparison_3d_plot(self, palette='warm'):
        """좌우 비교 및 교차 관계 3D 플롯"""
        
        data = self.split_data['test']
        colors = self.COLOR_PALETTES[palette]
        
        fig = plt.figure(figsize=(20, 15))
        
        # 6개 subplot 배치
        plot_configs = [
            # 좌우 개별 분석
            ('Stride_Len_L', 'Swing_Perc_L', 'Velocity', '왼쪽 보행 패턴'),
            ('Stride_Len_R', 'Swing_Perc_R', 'Velocity', '오른쪽 보행 패턴'),
            
            # 교차 분석
            ('Stride_Len_L', 'Swing_Perc_R', 'Velocity', '왼쪽 보폭 → 오른쪽 스윙'),
            ('Stride_Len_R', 'Swing_Perc_L', 'Velocity', '오른쪽 보폭 → 왼쪽 스윙'),
            
            # 대칭성 분석
            ('Stride_Len_L', 'Stride_Len_R', 'Velocity', '좌우 보폭 대칭성'),
            ('Swing_Perc_L', 'Swing_Perc_R', 'Velocity', '좌우 스윙 대칭성')
        ]
        
        for i, (x_var, y_var, z_var, title) in enumerate(plot_configs):
            ax = fig.add_subplot(2, 3, i+1, projection='3d')
            
            x = data[x_var].values
            y = data[y_var].values
            z = data[z_var].values
            
            # 속도 기반 색상 매핑
            scatter = ax.scatter(x, y, z, c=z, cmap='plasma', alpha=0.7, s=15)
            
            # 상관계수 계산
            corr_xy = np.corrcoef(x, y)[0, 1]
            corr_xz = np.corrcoef(x, z)[0, 1]
            corr_yz = np.corrcoef(y, z)[0, 1]
            
            ax.set_xlabel(f'{x_var.replace("_", " ")}')
            ax.set_ylabel(f'{y_var.replace("_", " ")}')
            ax.set_zlabel(f'{z_var}')
            ax.set_title(f'{title}\nr(x,y)={corr_xy:.3f}, r(x,z)={corr_xz:.3f}, r(y,z)={corr_yz:.3f}')
            
            # 각도 조정 (각 subplot마다 다른 최적 각도)
            angles = [45, 135, 225, 315, 90, 180]
            ax.view_init(elev=20, azim=angles[i])
            
            if i == 5:  # 마지막에만 컬러바
                plt.colorbar(scatter, ax=ax, shrink=0.8, label='Velocity (cm/s)')
        
        plt.tight_layout()
        
        # 저장
        comparison_path = os.path.join(self.output_dir, f'comparison_3d_analysis_{self.run_ts}.png')
        plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"종합 비교 3D 분석 저장: {comparison_path}")
        return comparison_path

def interactive_mode():
    """대화형 입력 모드"""
    print("인터랙티브 3D 시각화 설정")
    print("="*40)
    
    # 분석 타입 선택
    print("분석 타입:")
    print("1. 회전 GIF 생성")
    print("2. 다중 각도 정적 뷰")
    print("3. 구간별 상세 분석") 
    print("4. 전체 종합 분석")
    
    analysis_type = input("분석 타입 선택 (1-4): ").strip()
    
    # 색상 팔레트
    palette = input("색상 팔레트 (warm/cool/soft, 기본값: warm): ").strip() or 'warm'
    
    # 변수 선택 (1, 2번 타입용)
    if analysis_type in ['1', '2']:
        print("변수 선택:")
        print("X축 (보폭): Stride_Len_L 또는 Stride_Len_R")
        print("Y축 (스윙): Swing_Perc_L 또는 Swing_Perc_R")
        
        x_var = input("X축 변수 (기본값: Stride_Len_L): ").strip() or 'Stride_Len_L'
        y_var = input("Y축 변수 (기본값: Swing_Perc_L): ").strip() or 'Swing_Perc_L'
        
        if analysis_type == '1':
            frames = input("GIF 프레임 수 (기본값: 24): ").strip()
            frames = int(frames) if frames.isdigit() else 24
            return analysis_type, palette, x_var, y_var, frames
        else:
            return analysis_type, palette, x_var, y_var, None
    
    # 구간 선택 (3번 타입용)
    elif analysis_type == '3':
        print("구간 선택:")
        print("low: <46 cm/s")
        print("medium: 46-100 cm/s") 
        print("high: ≥100 cm/s")
        
        zone = input("구간 선택 (low/medium/high, 기본값: medium): ").strip() or 'medium'
        return analysis_type, palette, zone, None, None
    
    else:
        # 4번 전체 분석
                    return analysis_type, palette, None, None, None

def main():
    parser = argparse.ArgumentParser(description='인터랙티브 3D 보행 시각화')
    parser.add_argument('--csv', default="../gaitrite_full_dataset.csv", help='CSV 파일 경로')
    parser.add_argument('--test_list', default="../test_vids.txt", help='테스트 목록 경로')
    parser.add_argument('--type', choices=['1', '2', '3', '4'], help='분석 타입')
    parser.add_argument('--palette', choices=['warm', 'cool', 'soft'], default='warm', help='색상 팔레트')
    parser.add_argument('--x_var', default='Stride_Len_L', help='X축 변수')
    parser.add_argument('--y_var', default='Swing_Perc_L', help='Y축 변수')
    parser.add_argument('--zone', choices=['low', 'medium', 'high'], help='분석할 구간')
    parser.add_argument('--interactive', action='store_true', help='대화형 모드')
    
    args = parser.parse_args()
    
    # 시각화기 초기화
    visualizer = Interactive3DVisualizer(args.csv, args.test_list)
    
    # 데이터 로드 (독립 실행 모드)
    processor = SimpleGaitDataProcessor(args.csv, args.test_list)
    if not processor.load_and_split():
        return None
    
    visualizer.split_data = processor.split_data
    
    # 대화형 모드
    if args.interactive:
        result = interactive_mode()
        
        if len(result) == 5:  # 타입 1
            analysis_type, palette, x_var, y_var, frames = result
            if analysis_type == '1':
                visualizer.create_rotating_3d_gif(x_var, y_var, 'Velocity', 'test', palette, frames)
            
        elif len(result) == 4 and result[0] == '2':  # 타입 2
            analysis_type, palette, x_var, y_var = result
            visualizer.create_multi_angle_views(x_var, y_var, 'Velocity', 'test', palette)
            
        elif len(result) == 5 and result[0] == '3':  # 타입 3
            analysis_type, palette, zone, _, _ = result
            visualizer.create_zone_specific_3d(zone, palette)
            
        else:  # 타입 4
            analysis_type, palette, _, _, _ = result
            visualizer.run_comprehensive_3d_analysis(palette)
    
    else:
        # 명령줄 인자로 실행
        if args.type == '1':
            visualizer.create_rotating_3d_gif(args.x_var, args.y_var, 'Velocity', 'test', args.palette)
        elif args.type == '2':
            visualizer.create_multi_angle_views(args.x_var, args.y_var, 'Velocity', 'test', args.palette)
        elif args.type == '3':
            if args.zone:
                visualizer.create_zone_specific_3d(args.zone, args.palette)
            else:
                print("구간을 지정해주세요 (--zone low/medium/high)")
        elif args.type == '4':
            visualizer.run_comprehensive_3d_analysis(args.palette)
        else:
            print("분석 타입을 지정해주세요:")
            print("  --type 1: 회전 GIF")
            print("  --type 2: 다중 각도 뷰") 
            print("  --type 3: 구간별 분석")
            print("  --type 4: 전체 종합 분석")
            print("  --interactive: 대화형 모드")
            print("\n기본 실행: 전체 종합 분석을 시작합니다...")
            
            # 기본값으로 전체 종합 분석 실행
            visualizer.run_comprehensive_3d_analysis(args.palette)
    
    print(f"\n분석 완료! 결과는 {visualizer.output_dir}에 저장됨")
    return visualizer

if __name__ == "__main__":
    visualizer = main()