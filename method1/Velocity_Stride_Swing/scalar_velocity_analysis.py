import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import koreanize_matplotlib
import os
import argparse
from datetime import datetime
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class ScalarVelocityAnalyzer:
    """고정 속도값에서의 보폭-스윙 관계 분석기"""
    
    def __init__(self, csv_path="../gaitrite_full_dataset.csv", test_list_path="../test_vids.txt"):
        self.csv_path = csv_path
        self.test_list_path = test_list_path
        self.run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = f"scalar_analysis_{self.run_ts}"
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 기본 속도값들
        self.default_velocities = [25, 80, 125]
        self.velocity_band = 5  # ±5 cm/s 범위
        
        # 모델 우선순위 (단순한 것부터)
        self.model_priority = ['Linear', 'Log', 'Ridge', 'Lasso', 'Poly2', 'Poly3']
        
        # 색상 팔레트
        self.COLOR_PALETTES = {
            'warm': ["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"],
            'cool': ["#bee9e8", "#62b6cb", "#1b4965", "#cae9ff", "#5fa8d3"], 
            'soft': ["#cdb4db", "#ffc8dd", "#ffafcc", "#bde0fe", "#a2d2ff"]
        }
        
        # 분석할 4가지 관계
        self.relationships = [
            ('Stride_Len_L', 'Swing_Perc_L', '왼쪽 보폭 vs 왼쪽 스윙'),
            ('Stride_Len_R', 'Swing_Perc_R', '오른쪽 보폭 vs 오른쪽 스윙'),
            ('Stride_Len_L', 'Swing_Perc_R', '왼쪽 보폭 vs 오른쪽 스윙'),
            ('Stride_Len_R', 'Swing_Perc_L', '오른쪽 보폭 vs 왼쪽 스윙')
        ]
        
        self.data = None
        self.results = {}
        
    def load_data(self):
        """데이터 로드 및 기본 전처리"""
        if not os.path.exists(self.csv_path):
            print(f"오류: CSV 파일 없음: {self.csv_path}")
            return False
        
        try:
            self.data = pd.read_csv(self.csv_path, low_memory=False)
            
            # 필수 컬럼 확인
            required_cols = ["Velocity", "Stride_Len_L", "Stride_Len_R", "Swing_Perc_L", "Swing_Perc_R"]
            missing_cols = [col for col in required_cols if col not in self.data.columns]
            if missing_cols:
                print(f"오류: 필수 컬럼 누락: {missing_cols}")
                return False
            
            # NaN 제거 및 이상치 필터링
            self.data = self.data[required_cols].dropna()
            
            # 극단적 이상치 제거 (각 변수별 3시그마 범위)
            for col in required_cols:
                mean_val = self.data[col].mean()
                std_val = self.data[col].std()
                self.data = self.data[
                    (self.data[col] >= mean_val - 3*std_val) & 
                    (self.data[col] <= mean_val + 3*std_val)
                ]
            
            print(f"데이터 로드 완료: {len(self.data):,}개 샘플")
            print(f"속도 범위: {self.data['Velocity'].min():.1f} - {self.data['Velocity'].max():.1f} cm/s")
            
            return True
            
        except Exception as e:
            print(f"데이터 로드 오류: {e}")
            return False
    
    def get_velocity_band_data(self, velocity_value):
        """특정 속도값 ±band 범위의 데이터 추출"""
        return self.data[
            (self.data['Velocity'] >= velocity_value - self.velocity_band) &
            (self.data['Velocity'] <= velocity_value + self.velocity_band)
        ].copy()
    
    def _get_model(self, model_type):
        """모델 타입별 인스턴스 생성"""
        if model_type == 'Linear':
            return LinearRegression()
        elif model_type == 'Ridge':
            return Ridge(alpha=1.0)
        elif model_type == 'Lasso':
            return Lasso(alpha=0.01, max_iter=10000)
        elif model_type == 'Poly2':
            return Pipeline([
                ('poly', PolynomialFeatures(degree=2, include_bias=False)),
                ('scaler', StandardScaler()),
                ('reg', LinearRegression())
            ])
        elif model_type == 'Poly3':
            return Pipeline([
                ('poly', PolynomialFeatures(degree=3, include_bias=False)),
                ('scaler', StandardScaler()),
                ('reg', Ridge(alpha=1.0))
            ])
        elif model_type == 'Log':
            return LinearRegression()
        else:
            raise ValueError(f"알 수 없는 모델 타입: {model_type}")
    
    def _apply_log_transform(self, X):
        """log1p 변환 적용"""
        return np.log1p(np.clip(X, a_min=0, a_max=None))
    
    def fit_relationship_model(self, velocity_data, x_var, y_var, model_type):
        """특정 관계에 대한 모델 피팅"""
        if len(velocity_data) < 20:
            return None
        
        # 데이터 분할
        train_data, test_data = train_test_split(velocity_data, test_size=0.2, random_state=42)
        
        X_train = train_data[x_var].values.reshape(-1, 1)
        y_train = train_data[y_var].values
        X_test = test_data[x_var].values.reshape(-1, 1)
        y_test = test_data[y_var].values
        
        # Log 변환 적용
        if model_type == 'Log':
            X_train = self._apply_log_transform(X_train)
            X_test = self._apply_log_transform(X_test)
        
        # 모델 생성 및 훈련
        try:
            model = self._get_model(model_type)
            model.fit(X_train, y_train)
            
            # 예측 및 평가
            y_pred_train = model.predict(X_train)
            y_pred_test = model.predict(X_test)
            
            train_r2 = r2_score(y_train, y_pred_train)
            test_r2 = r2_score(y_test, y_pred_test)
            train_mae = mean_absolute_error(y_train, y_pred_train)
            test_mae = mean_absolute_error(y_test, y_pred_test)
            
            return {
                'model': model,
                'model_type': model_type,
                'x_var': x_var,
                'y_var': y_var,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'train_mae': train_mae,
                'test_mae': test_mae,
                'train_count': len(train_data),
                'test_count': len(test_data)
            }
            
        except Exception as e:
            print(f"    모델 {model_type} 피팅 실패: {e}")
            return None
    
    def analyze_velocity_relationships(self, velocity_value):
        """특정 속도값에서의 모든 관계 분석"""
        print(f"\nV0 = {velocity_value} cm/s 분석 중...")
        
        # 속도 밴드 데이터 추출
        velocity_data = self.get_velocity_band_data(velocity_value)
        
        if len(velocity_data) < 50:
            print(f"  경고: 샘플 부족 ({len(velocity_data)}개), 분석 건너뛰기")
            return None
        
        print(f"  분석 데이터: {len(velocity_data)}개 샘플")
        print(f"  실제 속도 범위: {velocity_data['Velocity'].min():.1f} - {velocity_data['Velocity'].max():.1f} cm/s")
        
        velocity_results = {}
        
        # 각 관계별 최적 모델 찾기
        for x_var, y_var, desc in self.relationships:
            print(f"  {desc} 분석 중...")
            
            best_model = None
            best_r2 = -np.inf
            all_models = []
            
            # 모든 모델 타입 시도
            for model_type in self.model_priority:
                result = self.fit_relationship_model(velocity_data, x_var, y_var, model_type)
                if result is not None:
                    all_models.append(result)
                    
                    # 최고 R² 모델 추적
                    if result['test_r2'] > best_r2:
                        best_r2 = result['test_r2']
                        best_model = result
            
            if best_model:
                print(f"    최적 모델: {best_model['model_type']} (R² = {best_r2:.3f})")
                
                velocity_results[f"{x_var}_to_{y_var}"] = {
                    'best': best_model,
                    'all_models': all_models
                }
            else:
                print(f"    모델 피팅 실패")
        
        return velocity_results
    
    def create_relationship_plots(self, velocity_value, velocity_results, palette='warm'):
        """관계별 시각화 (2x2 subplot)"""
        if not velocity_results:
            return
        
        colors = self.COLOR_PALETTES[palette]
        velocity_data = self.get_velocity_band_data(velocity_value)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'고정 속도 관계 분석 - V0 = {velocity_value} cm/s (±{self.velocity_band} cm/s, N={len(velocity_data)})', 
                    fontsize=14, fontweight='bold')
        
        plot_configs = [
            ('Stride_Len_L', 'Swing_Perc_L', '왼쪽 보폭 → 왼쪽 스윙', 0, 0),
            ('Stride_Len_R', 'Swing_Perc_R', '오른쪽 보폭 → 오른쪽 스윙', 0, 1),
            ('Stride_Len_L', 'Swing_Perc_R', '왼쪽 보폭 → 오른쪽 스윙', 1, 0),
            ('Stride_Len_R', 'Swing_Perc_L', '오른쪽 보폭 → 왼쪽 스윙', 1, 1)
        ]
        
        for x_var, y_var, title, row, col in plot_configs:
            ax = axes[row, col]
            relationship_key = f"{x_var}_to_{y_var}"
            
            if relationship_key not in velocity_results:
                ax.text(0.5, 0.5, '모델 없음', ha='center', va='center', transform=ax.transAxes)
                ax.set_title(title)
                continue
            
            best_model = velocity_results[relationship_key]['best']
            
            # 산점도
            x_values = velocity_data[x_var].values
            y_values = velocity_data[y_var].values
            
            scatter = ax.scatter(x_values, y_values, 
                               c=velocity_data['Velocity'], cmap='viridis', 
                               alpha=0.7, s=30)
            
            # 추세선
            x_range = np.linspace(x_values.min(), x_values.max(), 100)
            X_range = x_range.reshape(-1, 1)
            
            if best_model['model_type'] == 'Log':
                X_range = self._apply_log_transform(X_range)
            
            y_pred = best_model['model'].predict(X_range)
            ax.plot(x_range, y_pred, 'r-', linewidth=2, alpha=0.8, label='추세선')
            
            # 축 라벨 및 제목
            ax.set_xlabel(f'{x_var.replace("_", " ")} (cm)')
            ax.set_ylabel(f'{y_var.replace("_", " ")} (%)')
            ax.set_title(f'{title}\n{best_model["model_type"]}: R² = {best_model["test_r2"]:.3f}')
            ax.grid(True, alpha=0.3)
            ax.legend()
            
            # 컬러바
            plt.colorbar(scatter, ax=ax, label='실제 속도 (cm/s)')
        
        plt.tight_layout()
        
        # 저장
        plot_path = os.path.join(self.output_dir, f'scalar_V{velocity_value}_relationships_{self.run_ts}.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"  시각화 저장: {plot_path}")
    
    def run_scalar_analysis(self, velocity_values=None, palette='warm'):
        """고정 속도값들에 대한 전체 분석"""
        print("고정 속도값 관계 분석 시작")
        print("="*50)
        
        if not self.load_data():
            return False
        
        if velocity_values is None:
            velocity_values = self.default_velocities
        
        # 각 속도값별 분석
        for velocity in velocity_values:
            velocity_results = self.analyze_velocity_relationships(velocity)
            
            if velocity_results:
                # 결과 저장
                self.results[velocity] = velocity_results
                
                # 시각화 생성
                self.create_relationship_plots(velocity, velocity_results, palette)
                
                # 관계식 출력
                self.print_relationship_equations(velocity, velocity_results)
            else:
                print(f"  V0 = {velocity} cm/s 분석 실패")
        
        return True
    
    def print_relationship_equations(self, velocity_value, velocity_results):
        """관계식 출력"""
        print(f"\n  === V0 = {velocity_value} cm/s 관계식 ===")
        
        for relationship_key, result in velocity_results.items():
            best = result['best']
            x_var = best['x_var']
            y_var = best['y_var']
            
            print(f"  {x_var} → {y_var}:")
            
            # 공식 생성
            if best['model_type'] == 'Linear':
                coef = best['model'].coef_[0]
                intercept = best['model'].intercept_
                print(f"    {y_var} = {intercept:.3f} + {coef:.4f} × {x_var}")
            
            elif best['model_type'] == 'Log':
                coef = best['model'].coef_[0]
                intercept = best['model'].intercept_
                print(f"    {y_var} = {intercept:.3f} + {coef:.4f} × log1p({x_var})")
            
            elif best['model_type'] in ['Ridge', 'Lasso']:
                coef = best['model'].coef_[0]
                intercept = best['model'].intercept_
                print(f"    {y_var} = {intercept:.3f} + {coef:.4f} × {x_var} ({best['model_type']})")
            
            else:
                print(f"    {y_var} = {best['model_type']}({x_var})")
            
            print(f"    R² = {best['test_r2']:.3f}, MAE = {best['test_mae']:.2f}")
            print()
    
    def save_results(self):
        """결과를 CSV로 저장"""
        all_results = []
        
        for velocity, velocity_results in self.results.items():
            for relationship_key, result in velocity_results.items():
                best = result['best']
                
                # 공식 문자열 생성
                if best['model_type'] == 'Linear':
                    coef = best['model'].coef_[0]
                    intercept = best['model'].intercept_
                    formula = f"{best['y_var']} = {intercept:.3f} + {coef:.4f} * {best['x_var']}"
                elif best['model_type'] == 'Log':
                    coef = best['model'].coef_[0] 
                    intercept = best['model'].intercept_
                    formula = f"{best['y_var']} = {intercept:.3f} + {coef:.4f} * log1p({best['x_var']})"
                else:
                    formula = f"{best['y_var']} = {best['model_type']}({best['x_var']})"
                
                all_results.append({
                    'velocity_value': velocity,
                    'x_variable': best['x_var'],
                    'y_variable': best['y_var'],
                    'relationship': relationship_key,
                    'best_model': best['model_type'],
                    'formula': formula,
                    'train_r2': best['train_r2'],
                    'test_r2': best['test_r2'],
                    'train_mae': best['train_mae'],
                    'test_mae': best['test_mae'],
                    'train_count': best['train_count'],
                    'test_count': best['test_count']
                })
        
        # CSV 저장
        if all_results:
            results_df = pd.DataFrame(all_results)
            results_df = results_df.sort_values(['velocity_value', 'test_r2'], ascending=[True, False])
            
            csv_path = os.path.join(self.output_dir, f'scalar_relationships_{self.run_ts}.csv')
            results_df.to_csv(csv_path, index=False)
            print(f"결과 저장: {csv_path}")
        
        return self.output_dir
    
    def create_summary_plot(self, palette='warm'):
        """전체 속도값에 대한 요약 그래프"""
        if not self.results:
            return
        
        colors = self.COLOR_PALETTES[palette]
        
        # R² 성능 요약
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('고정 속도값별 관계 모델 성능 요약', fontsize=14, fontweight='bold')
        
        velocities = list(self.results.keys())
        relationships = ['Stride_Len_L_to_Swing_Perc_L', 'Stride_Len_R_to_Swing_Perc_R',
                        'Stride_Len_L_to_Swing_Perc_R', 'Stride_Len_R_to_Swing_Perc_L']
        relationship_names = ['왼보폭→왼스윙', '우보폭→우스윙', '왼보폭→우스윙', '우보폭→왼스윙']
        
        for i, (rel_key, rel_name) in enumerate(zip(relationships, relationship_names)):
            ax = axes[i//2, i%2]
            
            r2_scores = []
            for v in velocities:
                if rel_key in self.results[v]:
                    r2_scores.append(self.results[v][rel_key]['best']['test_r2'])
                else:
                    r2_scores.append(0)
            
            bars = ax.bar(velocities, r2_scores, color=colors[i], alpha=0.7)
            ax.set_xlabel('고정 속도값 (cm/s)')
            ax.set_ylabel('Test R² 점수')
            ax.set_title(f'{rel_name} 모델 성능')
            ax.grid(True, alpha=0.3)
            
            # 값 표시
            for bar, score in zip(bars, r2_scores):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{score:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        # 저장
        summary_path = os.path.join(self.output_dir, f'scalar_summary_{self.run_ts}.png')
        plt.savefig(summary_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"요약 시각화 저장: {summary_path}")

def interactive_mode():
    """대화형 입력 모드"""
    print("고정 속도값 관계 분석")
    print("="*40)
    
    # 속도값 입력
    velocity_input = input("분석할 속도값들 (쉼표 구분, 기본값: 25,80,125): ").strip()
    if velocity_input:
        try:
            velocity_values = [int(x.strip()) for x in velocity_input.split(",")]
        except ValueError:
            print("잘못된 입력, 기본값 사용")
            velocity_values = [25, 80, 125]
    else:
        velocity_values = [25, 80, 125]
    
    # 속도 밴드 설정
    band_input = input("속도 밴드 폭 (기본값: ±5 cm/s): ").strip()
    if band_input:
        try:
            band = int(band_input)
        except ValueError:
            print("잘못된 입력, 기본값 사용")
            band = 5
    else:
        band = 5
    
    # 색상 팔레트 선택
    palette_input = input("색상 팔레트 (warm/cool/soft, 기본값: warm): ").strip()
    palette = palette_input if palette_input in ['warm', 'cool', 'soft'] else 'warm'
    
    return velocity_values, band, palette

def main():
    parser = argparse.ArgumentParser(description='고정 속도값 관계 분석')
    parser.add_argument('--csv', default="../gaitrite_full_dataset.csv", help='CSV 파일 경로')
    parser.add_argument('--test_list', default="../test_vids.txt", help='테스트 목록 경로')
    parser.add_argument('--velocity', nargs='+', type=int, default=None, 
                       help='분석할 속도값들 (예: --velocity 25 80 125)')
    parser.add_argument('--band', type=int, default=5, help='속도 밴드 폭 (±N cm/s)')
    parser.add_argument('--palette', choices=['warm', 'cool', 'soft'], default='warm', 
                       help='색상 팔레트')
    parser.add_argument('--interactive', action='store_true', help='대화형 모드')
    
    args = parser.parse_args()
    
    # 대화형 모드 또는 명령줄 인자
    if args.interactive:
        velocity_values, band, palette = interactive_mode()
    else:
        velocity_values = args.velocity or [25, 80, 125]
        band = args.band
        palette = args.palette
    
    print(f"\n분석 파라미터:")
    print(f"  CSV: {args.csv}")
    print(f"  속도값들: {velocity_values}")
    print(f"  속도 밴드: ±{band} cm/s")
    print(f"  색상 팔레트: {palette}")
    
    # 분석기 초기화
    analyzer = ScalarVelocityAnalyzer(args.csv, args.test_list)
    analyzer.velocity_band = band
    
    # 분석 실행
    if analyzer.run_scalar_analysis(velocity_values, palette):
        # 요약 시각화
        analyzer.create_summary_plot(palette)
        
        # 결과 저장
        output_dir = analyzer.save_results()
        
        print(f"\n고정 속도값 분석 완료!")
        print(f"출력 디렉토리: {output_dir}")
        
        return analyzer
    else:
        print("분석 실패")
        return None

if __name__ == "__main__":
    analyzer = main()