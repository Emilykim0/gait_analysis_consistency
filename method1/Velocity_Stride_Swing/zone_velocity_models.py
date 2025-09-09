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
from sklearn.model_selection import train_test_split, KFold
import warnings
warnings.filterwarnings('ignore')

class ZoneVelocityModeler:
    """구간별 속도 예측 모델러"""
    
    def __init__(self, csv_path="../gaitrite_full_dataset.csv", test_list_path="../test_vids.txt"):
        self.csv_path = csv_path
        self.test_list_path = test_list_path
        self.run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = f"zone_models_{self.run_ts}"
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 구간 경계: 46cm/s와 100cm/s
        self.velocity_zones = {
            'low': {'min': 0, 'max': 46, 'name': '저속구간 (<46 cm/s)'},
            'medium': {'min': 46, 'max': 100, 'name': '중속구간 (46-100 cm/s)'},
            'high': {'min': 100, 'max': 1000, 'name': '고속구간 (≥100 cm/s)'}
        }
        
        # 모델 우선순위: 단순한 것부터
        self.model_priority = ['Linear', 'Log', 'Ridge', 'Lasso', 'Poly2', 'Poly3']
        
        # 색상 팔레트
        self.COLOR_PALETTES = {
            'warm': ["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"],
            'cool': ["#bee9e8", "#62b6cb", "#1b4965", "#cae9ff", "#5fa8d3"], 
            'soft': ["#cdb4db", "#ffc8dd", "#ffafcc", "#bde0fe", "#a2d2ff"]
        }
        
        self.zone_data = {}
        self.zone_results = {}
        
    def load_and_split_data(self):
        """데이터 로드 및 Video_Id 기반 분할 (환자/세션 누수 방지)"""
        if not os.path.exists(self.csv_path):
            print(f"오류: CSV 파일 없음: {self.csv_path}")
            return False
        
        df = pd.read_csv(self.csv_path, low_memory=False).copy()
        
        # 필수 컬럼 확인
        required_cols = ["VideoFile", "Velocity", "Stride_Len_L", "Stride_Len_R", "Swing_Perc_L", "Swing_Perc_R"]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            print(f"오류: 필수 컬럼 누락: {missing_cols}")
            return False

        # Video_Id 생성
        df["Video_Id"] = df["VideoFile"].astype(str).apply(lambda x: x.split("/")[-1].replace(".avi", ""))
        
        # 테스트 세트 분할 (test_vids.txt 있으면 사용)
        if os.path.exists(self.test_list_path):
            with open(self.test_list_path, "r") as f:
                test_ids = [line.strip() for line in f if line.strip()]
            
            test_df = df[df["Video_Id"].isin(test_ids)].copy()
            train_valid_df = df[~df["Video_Id"].isin(test_ids)].copy()
        else:
            # test_vids.txt 없으면 랜덤 분할
            unique_videos = df['Video_Id'].unique()
            train_valid_videos, test_videos = train_test_split(unique_videos, test_size=0.2, random_state=42)
            
            test_df = df[df["Video_Id"].isin(test_videos)].copy()
            train_valid_df = df[df["Video_Id"].isin(train_valid_videos)].copy()

        # Train/Valid 분할 (Video_Id 단위)
        unique_groups = train_valid_df['Video_Id'].unique()
        train_groups, valid_groups = train_test_split(unique_groups, test_size=0.2, random_state=42)
        
        train_df = train_valid_df[train_valid_df['Video_Id'].isin(train_groups)].copy()
        valid_df = train_valid_df[train_valid_df['Video_Id'].isin(valid_groups)].copy()

        print(f"데이터 분할 완료 | Train: {len(train_df)}, Valid: {len(valid_df)}, Test: {len(test_df)}")
        
        # 구간별로 데이터 정리
        for zone_key, zone_info in self.velocity_zones.items():
            zone_train = self._filter_by_zone(train_df, zone_key)
            zone_valid = self._filter_by_zone(valid_df, zone_key)
            zone_test = self._filter_by_zone(test_df, zone_key)
            
            self.zone_data[zone_key] = {
                'train': zone_train,
                'valid': zone_valid,
                'test': zone_test
            }
            
            print(f"{zone_info['name']}: Train={len(zone_train)}, Valid={len(zone_valid)}, Test={len(zone_test)}")
        
        return True
    
    def _filter_by_zone(self, data, zone_key):
        """속도 구간으로 데이터 필터링"""
        zone_info = self.velocity_zones[zone_key]
        filtered = data[(data['Velocity'] >= zone_info['min']) & (data['Velocity'] < zone_info['max'])].copy()
        # 필요 변수의 NaN 제거
        variables = ['Velocity', 'Stride_Len_L', 'Stride_Len_R', 'Swing_Perc_L', 'Swing_Perc_R']
        return filtered[variables].dropna()
    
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
    
    def _generate_formula_string(self, model_type, model, X_vars, y_var):
        """사람이 읽을 수 있는 공식 문자열 생성"""
        if model_type == 'Linear':
            coefs = model.coef_ if hasattr(model, 'coef_') else [0] * len(X_vars)
            intercept = model.intercept_ if hasattr(model, 'intercept_') else 0
            terms = [f"{intercept:.3f}"]
            for coef, var in zip(coefs, X_vars):
                sign = "+" if coef >= 0 else ""
                terms.append(f"{sign}{coef:.3f}*{var}")
            return f"{y_var} = " + " ".join(terms)
        elif model_type in ['Ridge', 'Lasso']:
            coefs = model.coef_ if hasattr(model, 'coef_') else [0] * len(X_vars)
            intercept = model.intercept_ if hasattr(model, 'intercept_') else 0
            terms = [f"{intercept:.3f}"]
            for coef, var in zip(coefs, X_vars):
                sign = "+" if coef >= 0 else ""
                terms.append(f"{sign}{coef:.3f}*{var}")
            return f"{y_var} = " + " ".join(terms)
        elif model_type == 'Log':
            coefs = model.coef_ if hasattr(model, 'coef_') else [0] * len(X_vars)
            intercept = model.intercept_ if hasattr(model, 'intercept_') else 0
            terms = [f"{intercept:.3f}"]
            for coef, var in zip(coefs, X_vars):
                sign = "+" if coef >= 0 else ""
                terms.append(f"{sign}{coef:.3f}*log1p({var})")
            return f"{y_var} = " + " ".join(terms)
        else:
            return f"{y_var} = {model_type}({', '.join(X_vars)})"
    
    def fit_model(self, zone_key, model_type):
        """구간별 모델 피팅 (하이퍼파라미터 최적화 포함)"""
        train_data = self.zone_data[zone_key]['train']
        valid_data = self.zone_data[zone_key]['valid']
        test_data = self.zone_data[zone_key]['test']
        
        if len(train_data) < 10:
            return None
            
        # 입력/출력 변수 정의
        X_vars = ['Stride_Len_L', 'Stride_Len_R', 'Swing_Perc_L', 'Swing_Perc_R']
        y_var = 'Velocity'
        
        # 훈련 데이터 준비
        X_train = train_data[X_vars].values
        y_train = train_data[y_var].values
        
        # Log 변환 적용
        if model_type == 'Log':
            X_train = self._apply_log_transform(X_train)
        
        # 하이퍼파라미터 최적화 (Ridge/Lasso)
        if model_type == 'Ridge':
            alphas = [0.1, 1.0, 10.0, 100.0]
            best_alpha, best_valid_r2 = 1.0, -np.inf
            
            for alpha in alphas:
                temp_model = Ridge(alpha=alpha)
                temp_model.fit(X_train, y_train)
                
                if len(valid_data) > 0:
                    X_valid = valid_data[X_vars].values
                    if model_type == 'Log':
                        X_valid = self._apply_log_transform(X_valid)
                    y_valid = valid_data[y_var].values
                    
                    y_pred_valid = temp_model.predict(X_valid)
                    valid_r2 = r2_score(y_valid, y_pred_valid)
                    
                    if valid_r2 > best_valid_r2:
                        best_alpha, best_valid_r2 = alpha, valid_r2
            
            model = Ridge(alpha=best_alpha)
            
        elif model_type == 'Lasso':
            alphas = [0.001, 0.01, 0.1, 1.0]
            best_alpha, best_valid_r2 = 0.01, -np.inf
            
            for alpha in alphas:
                temp_model = Lasso(alpha=alpha, max_iter=10000)
                temp_model.fit(X_train, y_train)
                
                if len(valid_data) > 0:
                    X_valid = valid_data[X_vars].values
                    if model_type == 'Log':
                        X_valid = self._apply_log_transform(X_valid)
                    y_valid = valid_data[y_var].values
                    
                    y_pred_valid = temp_model.predict(X_valid)
                    valid_r2 = r2_score(y_valid, y_pred_valid)
                    
                    if valid_r2 > best_valid_r2:
                        best_alpha, best_valid_r2 = alpha, valid_r2
            
            model = Lasso(alpha=best_alpha, max_iter=10000)
        else:
            model = self._get_model(model_type)
        
        # 최종 모델 훈련
        model.fit(X_train, y_train)
        
        # 성능 평가
        results = {'train_count': len(train_data)}
        
        # Valid 성능
        if len(valid_data) > 0:
            X_valid = valid_data[X_vars].values
            y_valid = valid_data[y_var].values
            if model_type == 'Log':
                X_valid = self._apply_log_transform(X_valid)
            
            y_pred_valid = model.predict(X_valid)
            valid_r2 = r2_score(y_valid, y_pred_valid)
            valid_mae = mean_absolute_error(y_valid, y_pred_valid)
            results['valid'] = {'r2': valid_r2, 'mae': valid_mae, 'count': len(valid_data)}
        else:
            results['valid'] = {'r2': np.nan, 'mae': np.nan, 'count': 0}
        
        # Test 성능
        if len(test_data) > 0:
            X_test = test_data[X_vars].values
            y_test = test_data[y_var].values
            if model_type == 'Log':
                X_test = self._apply_log_transform(X_test)
            
            y_pred_test = model.predict(X_test)
            test_r2 = r2_score(y_test, y_pred_test)
            test_mae = mean_absolute_error(y_test, y_pred_test)
            results['test'] = {'r2': test_r2, 'mae': test_mae, 'count': len(test_data)}
        else:
            results['test'] = {'r2': np.nan, 'mae': np.nan, 'count': 0}
        
        # 공식 생성
        formula = self._generate_formula_string(model_type, model, X_vars, y_var)
        
        return {
            'model': model,
            'model_type': model_type,
            'X_vars': X_vars,
            'y_var': y_var,
            'formula': formula,
            'results': results
        }
    
    def select_best_model(self, zone_key, use_cv=False):
        """최적 모델 선택 (Valid R² 우선, 동률시 MAE, 그래도 같으면 단순 모델)"""
        print(f"\n{self.velocity_zones[zone_key]['name']} 모델 선택 중...")
        
        candidates = []
        
        # 모든 모델 타입 시도
        for model_type in self.model_priority:
            try:
                result = self.fit_model(zone_key, model_type)
                if result is not None:
                    candidates.append(result)
            except Exception as e:
                print(f"  {model_type} 실패: {e}")
                continue
        
        if not candidates:
            print("  유효한 모델 없음")
            return None
        
        # K-Fold CV 사용 여부 결정
        if use_cv or len(self.zone_data[zone_key]['valid']) < 50:
            print("  K-Fold CV 모드로 모델 선택")
            return self._select_with_cv(zone_key, candidates)
        
        # 선정 기준: Valid R² 최대 → Valid MAE 최소 → 우선순위
        def selection_key(candidate):
            valid_r2 = candidate['results']['valid']['r2']
            valid_mae = candidate['results']['valid']['mae']
            
            # NaN 처리
            r2_score = valid_r2 if not np.isnan(valid_r2) else -np.inf
            mae_score = valid_mae if not np.isnan(valid_mae) else np.inf
            
            # 우선순위 인덱스 (낮을수록 우선)
            priority_idx = self.model_priority.index(candidate['model_type'])
            
            return (-r2_score, mae_score, priority_idx)
        
        candidates.sort(key=selection_key)
        best_model = candidates[0]
        
        print(f"  선택된 모델: {best_model['model_type']}")
        print(f"  Valid R²={best_model['results']['valid']['r2']:.3f}, MAE={best_model['results']['valid']['mae']:.2f}")
        
        return {
            'best': best_model,
            'all_candidates': candidates
        }
    
    def _select_with_cv(self, zone_key, candidates):
        """K-Fold CV로 모델 선택"""
        train_data = self.zone_data[zone_key]['train']
        valid_data = self.zone_data[zone_key]['valid']
        
        # Train + Valid 합쳐서 CV
        combined_data = pd.concat([train_data, valid_data], ignore_index=True)
        
        X_vars = ['Stride_Len_L', 'Stride_Len_R', 'Swing_Perc_L', 'Swing_Perc_R']
        X = combined_data[X_vars].values
        y = combined_data['Velocity'].values
        
        cv_results = []
        
        for candidate in candidates:
            model_type = candidate['model_type']
            cv_scores = []
            
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
            
            for train_idx, val_idx in kf.split(X):
                X_cv_train, X_cv_val = X[train_idx], X[val_idx]
                y_cv_train, y_cv_val = y[train_idx], y[val_idx]
                
                # Log 변환
                if model_type == 'Log':
                    X_cv_train = self._apply_log_transform(X_cv_train)
                    X_cv_val = self._apply_log_transform(X_cv_val)
                
                # 모델 훈련
                cv_model = self._get_model(model_type)
                cv_model.fit(X_cv_train, y_cv_train)
                
                # 평가
                y_pred = cv_model.predict(X_cv_val)
                cv_r2 = r2_score(y_cv_val, y_pred)
                cv_scores.append(cv_r2)
            
            avg_cv_r2 = np.mean(cv_scores)
            cv_results.append((candidate, avg_cv_r2))
            
            print(f"  {model_type} CV R²: {avg_cv_r2:.3f}")
        
        # CV 점수로 최적 선택
        cv_results.sort(key=lambda x: -x[1])  # R² 내림차순
        best_candidate = cv_results[0][0]
        
        print(f"  CV 선택 모델: {best_candidate['model_type']} (CV R²={cv_results[0][1]:.3f})")
        
        return {
            'best': best_candidate,
            'all_candidates': candidates,
            'cv_scores': cv_results
        }
    
    def run_zone_analysis(self, use_cv=False):
        """구간별 분석 실행"""
        print("구간별 속도 예측 모델 분석 시작")
        print("="*60)
        
        if not self.load_and_split_data():
            return False
        
        # 각 구간별 분석
        for zone_key, zone_info in self.velocity_zones.items():
            print(f"\n{zone_info['name']} 분석")
            print("-"*40)
            
            # 최적 모델 선택
            model_results = self.select_best_model(zone_key, use_cv)
            if model_results is None:
                print("  모델 구축 실패")
                continue
            
            best_model = model_results['best']
            
            # Test 성능 (최종 평가)
            test_r2 = best_model['results']['test']['r2']
            test_mae = best_model['results']['test']['mae']
            
            print(f"  최종 Test 성능: R²={test_r2:.3f}, MAE={test_mae:.2f}")
            print(f"  공식: {best_model['formula']}")
            
            # 임계값 설정 (Valid MAE 기반)
            threshold = best_model['results']['valid']['mae'] * 1.5
            print(f"  권장 임계값: ±{threshold:.1f} cm/s")
            
            # 결과 저장
            self.zone_results[zone_key] = model_results

        print("\n=== 구간별 데이터 통계표 ===")
        summary_rows = []
        total_all = 0
        for zone_key, zone_info in self.velocity_zones.items():
            train_n = len(self.zone_data[zone_key]['train'])
            valid_n = len(self.zone_data[zone_key]['valid'])
            test_n = len(self.zone_data[zone_key]['test'])
            total_all += (train_n + valid_n + test_n)
            summary_rows.append((zone_info['name'], train_n, valid_n, test_n))

        # 비율 계산해서 출력
        for name, train_n, valid_n, test_n in summary_rows:
            subtotal = train_n + valid_n + test_n
            ratio = subtotal / total_all * 100 if total_all > 0 else 0
            print(f"{name:20} | Train={train_n:4} | Valid={valid_n:4} | Test={test_n:4} | 전체비율={ratio:5.1f}%")

        return True

    
    def create_visualizations(self):
        """구간별 모델 성능 시각화"""
        print("\n시각화 생성 중...")
        
        # 1. 구간별 성능 비교
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('구간별 속도 예측 모델 성능', fontsize=16, fontweight='bold')
        
        zones = []
        valid_r2s = []
        test_r2s = []
        valid_maes = []
        test_maes = []
        
        for zone_key, results in self.zone_results.items():
            if results is not None:
                best = results['best']
                zones.append(zone_key)
                valid_r2s.append(best['results']['valid']['r2'])
                test_r2s.append(best['results']['test']['r2'])
                valid_maes.append(best['results']['valid']['mae'])
                test_maes.append(best['results']['test']['mae'])
        
        # R² 비교
        ax1 = axes[0, 0]
        x = np.arange(len(zones))
        width = 0.35
        ax1.bar(x - width/2, valid_r2s, width, label='Valid R²', color=self.COLOR_PALETTES['warm'][0])
        ax1.bar(x + width/2, test_r2s, width, label='Test R²', color=self.COLOR_PALETTES['warm'][1])
        ax1.set_xlabel('속도 구간')
        ax1.set_ylabel('R² 점수')
        ax1.set_title('구간별 R² 성능')
        ax1.set_xticks(x)
        ax1.set_xticklabels(zones)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # MAE 비교
        ax2 = axes[0, 1]
        ax2.bar(x - width/2, valid_maes, width, label='Valid MAE', color=self.COLOR_PALETTES['warm'][2])
        ax2.bar(x + width/2, test_maes, width, label='Test MAE', color=self.COLOR_PALETTES['warm'][3])
        ax2.set_xlabel('속도 구간')
        ax2.set_ylabel('MAE (cm/s)')
        ax2.set_title('구간별 MAE 성능')
        ax2.set_xticks(x)
        ax2.set_xticklabels(zones)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 데이터 분포
        ax3 = axes[1, 0]
        train_counts = [len(self.zone_data[z]['train']) for z in zones]
        valid_counts = [len(self.zone_data[z]['valid']) for z in zones]
        test_counts = [len(self.zone_data[z]['test']) for z in zones]
        
        ax3.bar(x - width, train_counts, width, label='Train', color=self.COLOR_PALETTES['cool'][0])
        ax3.bar(x, valid_counts, width, label='Valid', color=self.COLOR_PALETTES['cool'][1])
        ax3.bar(x + width, test_counts, width, label='Test', color=self.COLOR_PALETTES['cool'][2])
        ax3.set_xlabel('속도 구간')
        ax3.set_ylabel('샘플 수')
        ax3.set_title('구간별 데이터 분포')
        ax3.set_xticks(x)
        ax3.set_xticklabels(zones)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 요약 통계
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        summary_text = "Summary\n\n"
        for i, zone_key in enumerate(zones):
            if zone_key in self.zone_results and self.zone_results[zone_key] is not None:
                best = self.zone_results[zone_key]['best']
                summary_text += f"{zone_key.upper()} zone:\n"
                summary_text += f"  model: {best['model_type']}\n"
                summary_text += f"  Test R²: {best['results']['test']['r2']:.3f}\n"
                summary_text += f"  Test MAE: {best['results']['test']['mae']:.2f}\n"
                summary_text += f"  sample: {best['results']['train_count']}\n\n"
        
        ax4.text(0.05, 0.95, summary_text, transform=ax4.transAxes, 
                fontsize=11, verticalalignment='top', fontfamily='monospace')
        
        plt.tight_layout()
        
        # 저장
        plot_path = os.path.join(self.output_dir, f'zone_model_performance_{self.run_ts}.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"시각화 저장: {plot_path}")
    
    def save_results(self):
        """결과를 CSV 파일로 저장"""
        detailed_data = []
        best_models_data = []
        
        for zone_key, zone_results in self.zone_results.items():
            if zone_results is None:
                continue
                
            zone_name = self.velocity_zones[zone_key]['name']
            
            # 모든 후보 모델
            for candidate in zone_results['all_candidates']:
                detailed_data.append({
                    'zone': zone_key,
                    'zone_name': zone_name,
                    'model_type': candidate['model_type'],
                    'formula': candidate['formula'],
                    'train_count': candidate['results']['train_count'],
                    'valid_r2': candidate['results']['valid']['r2'],
                    'valid_mae': candidate['results']['valid']['mae'],
                    'test_r2': candidate['results']['test']['r2'],
                    'test_mae': candidate['results']['test']['mae'],
                    'is_best': candidate == zone_results['best']
                })
            
            # 최적 모델만
            best = zone_results['best']
            best_models_data.append({
                'zone': zone_key,
                'zone_name': zone_name,
                'model_type': best['model_type'],
                'formula': best['formula'],
                'train_count': best['results']['train_count'],
                'valid_r2': best['results']['valid']['r2'],
                'valid_mae': best['results']['valid']['mae'],
                'test_r2': best['results']['test']['r2'],
                'test_mae': best['results']['test']['mae'],
                'threshold': best['results']['valid']['mae'] * 1.5
            })
        
        # 상세 결과 저장
        if detailed_data:
            detailed_df = pd.DataFrame(detailed_data)
            detailed_df = detailed_df.sort_values(['zone', 'valid_r2'], ascending=[True, False])
            detailed_path = os.path.join(self.output_dir, f'zone_all_models_{self.run_ts}.csv')
            detailed_df.to_csv(detailed_path, index=False)
            print(f"상세 결과 저장: {detailed_path}")
        
        # 최적 모델 저장
        if best_models_data:
            best_df = pd.DataFrame(best_models_data)
            best_df = best_df.sort_values('valid_r2', ascending=False)
            best_path = os.path.join(self.output_dir, f'zone_best_models_{self.run_ts}.csv')
            best_df.to_csv(best_path, index=False)
            print(f"최적 모델 저장: {best_path}")
        
        return self.output_dir

def interactive_mode():
    """대화형 모드"""
    print("구간별 속도 예측 모델 분석")
    print("="*50)
    
    # CSV 경로 (기본값 설정)
    csv_path = "../gaitrite_full_dataset.csv"
    test_list_path = "../test_vids.txt"
    
    # CV 사용 여부
    use_cv_input = input("K-Fold CV 사용? (y/N): ").strip().lower()
    use_cv = use_cv_input in ['y', 'yes']
    
    return csv_path, test_list_path, use_cv

def main():
    parser = argparse.ArgumentParser(description='구간별 속도 예측 모델 분석')
    parser.add_argument('--csv', default="../gaitrite_full_dataset.csv", help='CSV 파일 경로')
    parser.add_argument('--test_list', default="../test_vids.txt", help='테스트 목록 경로')
    parser.add_argument('--use_cv', action='store_true', help='K-Fold CV 사용')
    parser.add_argument('--interactive', action='store_true', help='대화형 모드')
    
    args = parser.parse_args()
    
    # 대화형 모드 또는 명령줄 인자
    if args.interactive:
        csv_path, test_list_path, use_cv = interactive_mode()
    else:
        csv_path = args.csv
        test_list_path = args.test_list
        use_cv = args.use_cv
    
    print(f"사용 파라미터:")
    print(f"  CSV: {csv_path}")
    print(f"  테스트 목록: {test_list_path}")
    print(f"  K-Fold CV: {use_cv}")
    
    # 분석기 초기화
    modeler = ZoneVelocityModeler(csv_path, test_list_path)
    
    # 분석 실행
    if modeler.run_zone_analysis(use_cv):
        # 시각화 생성
        modeler.create_visualizations()
        
        # 결과 저장
        output_dir = modeler.save_results()
        
        print(f"\n구간별 분석 완료!")
        print(f"출력 디렉토리: {output_dir}")
        
        return modeler
    else:
        print("분석 실패")
        return None

if __name__ == "__main__":
    modeler = main()
    