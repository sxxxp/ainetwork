import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import sys
import os

# ==========================================
# 1. 고성능 데이터 로드 및 구조 변환 (Melt)
# ==========================================
print("전체 데이터셋 로드를 시작합니다... (pyarrow 엔진 사용)")

filename = "dataset/train_1.csv"

if not os.path.exists(filename):
    print(f"Error: '{filename}' 파일을 찾을 수 없습니다. 파일명을 확인해 주세요.")
    sys.exit()

try:
    df_raw = pd.read_csv(filename, engine="pyarrow")
except Exception:
    df_raw = pd.read_csv(filename)

if "Id" in df_raw.columns:
    df_raw = df_raw.drop(columns=["Id"])

print(f"원본 데이터 로드 완료: {df_raw.shape[0]}개 웹페이지 발견.")
print("가로 구조를 세로 시계열 구조로 변환 중 (Melt)...")

df_raw["Page"] = df_raw["Page"].astype("category")
df = df_raw.melt(id_vars=["Page"], var_name="timestamp", value_name="packet_count")
del df_raw  # 메모리 해제

print("데이터 타입 압축 및 정렬 중...")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df["packet_count"] = df["packet_count"].fillna(0).astype("float32")

# 극단적인 트래픽 편차 조정을 위한 로그 변환
df["packet_count"] = np.log1p(df["packet_count"]).astype("float32")

# 시계열 순서 정렬 보장
df = df.sort_values(by=["Page", "timestamp"]).reset_index(drop=True)
print(f"구조 변환 완료! 총 학습 데이터 행 수: {len(df):,}")

# ==========================================
# 2. 고급 시계열 피처 생성 및 타겟 인코딩
# ==========================================
print("AI 모델용 고도화 시계열 피처 생성 중...")

# [해결책 1] 페이지별 기본 체급(베이스라인) 인지를 위한 타겟 인코딩 추가
# 각 페이지의 로그 트래픽 평균을 계산하여 모델에게 '이 페이지의 원래 크기'를 알려줍니다.
page_mean = df.groupby("Page", observed=True)["packet_count"].mean().reset_index()
page_mean.columns = ["Page", "page_mean"]
df = df.merge(page_mean, on="Page", how="left")

LOOKBACK_WINDOW = 7  

# 기본 Lag 피처 생성
for i in range(1, LOOKBACK_WINDOW + 1):
    df[f"lag_{i}"] = df.groupby("Page", observed=True)["packet_count"].shift(i)

# 차분 피처 (전날 대비 변화량) - 시계열의 방향성 학습
df["lag_diff_1"] = df["lag_1"] - df["lag_2"]
df["lag_diff_2"] = df["lag_2"] - df["lag_3"]

# 이동 평균 및 이동 표준편차 (변동성 수치화)
df["rolling_mean_3"] = (
    df.groupby("Page", observed=True)["packet_count"]
    .shift(1).rolling(window=3).mean().reset_index(0, drop=True)
)
df["rolling_mean_7"] = (
    df.groupby("Page", observed=True)["packet_count"]
    .shift(1).rolling(window=7).mean().reset_index(0, drop=True)
)
df["rolling_std_7"] = (
    df.groupby("Page", observed=True)["packet_count"]
    .shift(1).rolling(window=7).std().reset_index(0, drop=True)
).fillna(0)

# 시간 피처
df["day_of_week"] = df["timestamp"].dt.dayofweek.astype("int8")
df["day"] = df["timestamp"].dt.day.astype("int8")

# 정답지 생성 및 결측치 제거
df["target"] = df["packet_count"]
df = df.dropna().reset_index(drop=True)

# 피처 리스트 정의
feature_cols = ["page_mean"] + [f"lag_{i}" for i in range(1, LOOKBACK_WINDOW + 1)] + [
    "lag_diff_1", "lag_diff_2",
    "rolling_mean_3", "rolling_mean_7", "rolling_std_7",
    "day_of_week", "day"
]
X = df[feature_cols]
y = df["target"]

# ==========================================
# 3. 데이터셋 분할 (시계열 순서 유지)
# ==========================================
split_index = int(len(X) * 0.8)
X_train, X_val = X.iloc[:split_index], X.iloc[split_index:]
y_train, y_val = y.iloc[:split_index], y.iloc[split_index:]

del X, y, df  # 메모리 해제

# ==========================================
# 4. LightGBM 모델 학습 (학습률 조정 및 과적합 방지)
# ==========================================
print("LightGBM 모델 고도화 학습을 시작합니다...")
train_data = lgb.Dataset(X_train, label=y_train)
val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

params = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.08,        # 학습 속도를 조금 올려 다양한 피처 조합을 빠르게 탐색
    "num_leaves": 127,
    "max_depth": -1,
    "min_data_in_leaf": 50,       
    "reg_alpha": 0.1,             
    "reg_lambda": 1.0,            
    "feature_fraction": 0.8,
    "verbose": -1,
    "n_jobs": -1,
}

model = lgb.train(
    params,
    train_data,
    num_boost_round=2000,         
    valid_sets=[train_data, val_data],
    callbacks=[lgb.early_stopping(stopping_rounds=100), lgb.log_evaluation(100)], # 정체 방지를 위해 스텝 확장
)

# ==========================================
# 5. 다각적 성능 평가 및 시각화 저장
# ==========================================
print("학습 완료. 다각적 평가 메트릭 계산 중...")
y_pred = model.predict(X_val)

# [해결책 2] 스케일 왜곡 없는 로그 공간에서의 진짜 설명력(R2) 확인
r2_log = r2_score(y_val, y_pred)

# 원본 트래픽 수치 스케일로 복원 후 평가
y_val_org = np.expm1(y_val)
y_pred_org = np.expm1(y_pred)
rmse_org = np.sqrt(mean_squared_error(y_val_org, y_pred_org))
r2_org = r2_score(y_val_org, y_pred_org)

print("\n" + "="*40)
print("[최종 디버깅 및 검증 결과]")
print(f"1. Log-Scale R2 Score (왜곡 없는 모델 본연의 성능): {r2_log:.4f}")
print(f"2. Original-Scale R2 Score (초대형 페이지 반영 성능): {r2_org:.4f}")
print(f"3. Original-Scale RMSE (평균 트래픽 오차): {rmse_org:.4f}")
print("="*40)

# 변수 중요도 출력
importance = model.feature_importance(importance_type='gain')
feat_imp = pd.Series(importance, index=feature_cols).sort_values(ascending=False)
print("\n[업데이트된 피처 중요도 Top 5]")
print(feat_imp.head(5))

# 결과 시각화 업데이트
plt.figure(figsize=(12, 6))
plt.plot(y_val_org.values[:200], label="Actual Traffic", color="blue", alpha=0.6)
plt.plot(y_pred_org[:200], label="Predicted Traffic", color="red", linestyle="--")
plt.title("Kaggle Web Traffic Prediction Result (Final Optimized)")
plt.xlabel("Data Points")
plt.ylabel("Traffic Count (Original Scale)")
plt.legend()
plt.grid(True)
plt.savefig("kaggle_traffic_result_full.png")
print("\n결과 그래프가 'kaggle_traffic_result_full.png'로 업데이트되었습니다.")

model.save_model("traffic_predict_lgb_model.txt")