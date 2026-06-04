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

# 파일명이 맞는지 확인하세요. 개수 제한(nrows)을 완전히 제거했습니다.
filename = "dataset/train_1.csv"

if not os.path.exists(filename):
    print(f"Error: '{filename}' 파일을 찾을 수 없습니다. 파일명을 확인해 주세요.")
    sys.exit()

# 메모리 최적화를 위해 pyarrow 엔진으로 읽어옵니다. (pandas 최신버전 권장)
try:
    df_raw = pd.read_csv(filename, engine="pyarrow")
except Exception:
    # pyarrow가 없을 경우 기본 엔진으로 읽되, 최대한 가볍게 로드
    df_raw = pd.read_csv(filename)

if "Id" in df_raw.columns:
    df_raw = df_raw.drop(columns=["Id"])

print(f"원본 데이터 로드 완료: {df_raw.shape[0]}개 웹페이지 발견.")
print(
    "가로 구조를 세로 시계열 구조로 변환 중 (Melt)... 용량이 커서 시간이 다소 소요될 수 있습니다."
)

# 데이터 압축을 위해 Page 컬럼을 카테고리 타입으로 사전 변환
df_raw["Page"] = df_raw["Page"].astype("category")

# 가로로 나열된 날짜 컬럼들을 세로 행(timestamp)으로 녹임
df = df_raw.melt(id_vars=["Page"], var_name="timestamp", value_name="packet_count")
del df_raw  # 메모리 확보를 위해 원본 객체 즉시 삭제

print("데이터 타입 압축 및 정렬 중...")
# 날짜 변환 및 32비트 다운캐스팅으로 메모리 절약
df["timestamp"] = pd.to_datetime(df["timestamp"])
df["packet_count"] = df["packet_count"].fillna(0).astype("float32")

# 시계열 순서대로 정렬
df = df.sort_values(by=["Page", "timestamp"]).reset_index(drop=True)
print(f"구조 변환 완료! 총 학습 데이터 행 수: {len(df):,}")

# ==========================================
# 2. 고속 시계열 피처 생성 (Lag, Rolling)
# ==========================================
print("AI 모델용 시계열 피처 생성 중...")
LOOKBACK_WINDOW = 5  # 과거 5일의 데이터를 기반으로 예측

# 전체 데이터가 클 때는 groupby().shift()가 느려질 수 있으므로 최적화하여 생성
for i in range(1, LOOKBACK_WINDOW + 1):
    df[f"lag_{i}"] = df.groupby("Page", observed=True)["packet_count"].shift(i)

# 3일 이동 평균 피처 생성
df["rolling_mean_3"] = (
    df.groupby("Page", observed=True)["packet_count"]
    .shift(1)
    .rolling(window=3)
    .mean()
    .reset_index(0, drop=True)
)

# 정답지 생성 및 결측치 제거
df["target"] = df["packet_count"]
df = df.dropna().reset_index(drop=True)

# 사용할 피처 지정
feature_cols = [f"lag_{i}" for i in range(1, LOOKBACK_WINDOW + 1)] + ["rolling_mean_3"]
X = df[feature_cols]
y = df["target"]

# ==========================================
# 3. 데이터셋 분할 (시계열 순서 유지)
# ==========================================
split_index = int(len(X) * 0.8)
X_train, X_val = X.iloc[:split_index], X.iloc[split_index:]
y_train, y_val = y.iloc[:split_index], y.iloc[split_index:]

# 메모리 절약을 위해 미사용 df 삭제
del X, y, df

# ==========================================
# 4. LightGBM 대용량 데이터셋 전용 학습
# ==========================================
print("LightGBM 모델 학습을 시작합니다...")
train_data = lgb.Dataset(X_train, label=y_train)
val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

params = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.05,
    "num_leaves": 31,  # 데이터가 많으므로 트리 표현력을 31로 복구
    "max_depth": -1,  # 깊이 제한 해제
    "verbose": -1,
    "n_jobs": -1,  # 노트북 CPU 코어 전체 활용
}

model = lgb.train(
    params,
    train_data,
    num_boost_round=1000,  # 전체 데이터이므로 라운드 수를 1000으로 증가
    valid_sets=[train_data, val_data],
    callbacks=[lgb.early_stopping(stopping_rounds=30), lgb.log_evaluation(100)],
)

# ==========================================
# 5. 성능 평가 및 시각화 자료 저장 (PPT용)
# ==========================================
print("학습 완료. 모델 평가 중...")
y_pred = model.predict(X_val)
rmse = np.sqrt(mean_squared_error(y_val, y_pred))
r2 = r2_score(y_val, y_pred)

print("\n[전체 데이터 검증 결과]")
print(f"RMSE (평균 오차 값): {rmse:.4f}")
print(f"R2 Score (모델 설명력): {r2:.4f} (1에 가까울수록 정확함)")

# 전체 데이터 중 일부 구간(200개 포인트)의 예측 트렌드 시각화
plt.figure(figsize=(12, 6))
plt.plot(y_val.values[:200], label="Actual Traffic", color="blue", alpha=0.6)
plt.plot(y_pred[:200], label="Predicted Traffic", color="red", linestyle="--")
plt.title("Kaggle Web Traffic Prediction Result (Full Dataset)")
plt.xlabel("Data Points")
plt.ylabel("Traffic Count")
plt.legend()
plt.grid(True)
plt.savefig("kaggle_traffic_result_full.png")
print("결과 그래프가 'kaggle_traffic_result_full.png'로 저장되었습니다.")

# 모델 파일 저장 -> 추후 eBPF C 파일과 연동할 Python 에이전트 프로그램에서 로드함
model.save_model("traffic_predict_lgb_model.txt")
print("최종 대용량 학습 모델 저장 완료: 'traffic_predict_lgb_model.txt'")
