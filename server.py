import subprocess
import os
import numpy as np
import pandas as pd
import lightgbm as lgb

# 1. 학습된 LightGBM 모델 로드
MODEL_PATH = "traffic_predict_lgb_model.txt"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"모델 파일을 찾을 수 없습니다: {MODEL_PATH}")

model = lgb.Booster(model_file=MODEL_PATH)


# 2. 리눅스 커널 파라미터(sysctl) 설정 함수
def set_sysctl(key, value):
    try:
        command = f"sudo sysctl -w {key}={value}"
        subprocess.run(command, shell=True, check=True, stdout=subprocess.DEVNULL)
        print(f"[커널 설정] {key} -> {value}")
    except subprocess.CalledProcessError:
        # 윈도우 환경이거나 권한이 없을 때 부드럽게 넘어가기 위한 예외 처리
        print(f"[시뮬레이션 확인] {key} 값을 {value}(으)로 변경 요청함 (실환경 수정을 위해선 sudo 필요)")


# 3. 데이터 체급(Max 2,000)에 맞춘 TCP 동적 제어 함수
def adjust_tcp_settings_by_forecast(predicted_packet_count):
    print(f"\n[시스템 모니터링] 다음 구간 예측 트래픽: {predicted_packet_count:.2f} (최대 스케일: 2,000)")
    
    # [단계 1] 피크 트래픽 상태 (예측값이 1,500 이상일 때)
    # 2,000에 근접하면 소형 서버 환경에서는 자원이 병목될 수 있으므로 선제적 방어 조치를 취합니다.
    if predicted_packet_count >= 1500:
        print("🚨 [경고] 데이터셋 기준 최고 수준의 피크 트래픽이 예상됩니다. TCP 큐를 확장합니다.")
        
        # 기본 128~1024인 연결 대기 큐를 4,096까지 늘려 순간적인 트래픽 폭주로 인한 접속 드랍 방지
        set_sysctl("net.core.somaxconn", 4096)
        set_sysctl("net.ipv4.tcp_max_syn_backlog", 2048)
        
        # 트래픽이 몰릴 때 소켓이 모자라지 않도록 TIME_WAIT 소켓 재사용 허용
        set_sysctl("net.ipv4.tcp_tw_reuse", 1)
        
        # 불필요하게 웅크리고 있는 소켓 자원을 빨리 회수하기 위해 타임아웃 단축
        set_sysctl("net.ipv4.tcp_fin_timeout", 20)
        
    # [단계 2] 중간 트래픽 상태 (예측값이 800 ~ 1,500 미만일 때)
    elif predicted_packet_count >= 800:
        print("⚠️ [주의] 트래픽이 중간 레벨로 상승 중입니다. 안정 모드로 전환합니다.")
        set_sysctl("net.core.somaxconn", 2048)
        set_sysctl("net.ipv4.tcp_max_syn_backlog", 1024)
        set_sysctl("net.ipv4.tcp_tw_reuse", 1)
        set_sysctl("net.ipv4.tcp_fin_timeout", 30)
        
    # [단계 3] 트래픽이 적은 안전 상태 (예측값이 800 미만일 때)
    # 평소에는 서버 자원을 과도하게 잡아두지 않고 기본 상태를 유지해 전력 및 메모리를 아낍니다.
    else:
        print("✅ [정상] 트래픽이 평온합니다. 경량 그린-IT 모드로 운영합니다.")
        set_sysctl("net.core.somaxconn", 512)  # 임베디드/경량 서버 적정 수준
        set_sysctl("net.ipv4.tcp_max_syn_backlog", 512)
        set_sysctl("net.ipv4.tcp_tw_reuse", 0)
        set_sysctl("net.ipv4.tcp_fin_timeout", 60)


# 4. 테스트 실행
# 4. 실환경 시뮬레이션 테스트 루틴 (여러 단계의 트래픽 상황을 가동)
if __name__ == "__main__":
    print("=" * 60)
    print("🚀 데이터 체급 맞춤형 TCP 동적 최적화 컨트롤러 시뮬레이션을 시작합니다.")
    print("=" * 60)
    
    scenarios = [
        {
            "name": "Scenario 1: 주말 새벽 (경량/안정 상태 예상)",
            "features": {
                'page_mean': [3.5],       # 전체 평균이 낮은 소형 페이지 혹은 비성수기 시간대
                'lag_1': [3.2], 'lag_2': [3.1], 'lag_3': [3.3], 'lag_4': [3.4], 'lag_5': [3.5], 'lag_6': [3.2], 'lag_7': [3.6],
                'lag_diff_1': [0.1], 'lag_diff_2': [-0.2],
                'rolling_mean_3': [3.2], 'rolling_mean_7': [3.33], 'rolling_std_7': [0.15],
                'day_of_week': [6], 'day': [7]  # 일요일
            }
        },
        {
            "name": "Scenario 2: 평일 일과 시간 (중간 트래픽/주의 상태 예상)",
            "features": {
                'page_mean': [6.2],       # 중간 체급의 페이지
                'lag_1': [6.5], 'lag_2': [6.4], 'lag_3': [6.2], 'lag_4': [6.1], 'lag_5': [6.0], 'lag_6': [5.9], 'lag_7': [5.8],
                'lag_diff_1': [0.1], 'lag_diff_2': [0.2],
                'rolling_mean_3': [6.37], 'rolling_mean_7': [6.12], 'rolling_std_7': [0.22],
                'day_of_week': [2], 'day': [3]  # 수요일
            }
        },
        {
            "name": "Scenario 3: 대규모 이벤트 및 피크 타임 (최고 트래픽/위험 상태 예상)",
            "features": {
                'page_mean': [7.5],       # 로그 스케일에서 7.5는 expm1 적용 시 약 1,800개의 높은 트래픽을 유도함
                'lag_1': [7.6], 'lag_2': [7.5], 'lag_3': [7.4], 'lag_4': [7.3], 'lag_5': [7.2], 'lag_6': [7.1], 'lag_7': [7.0],
                'lag_diff_1': [0.1], 'lag_diff_2': [0.1],
                'rolling_mean_3': [7.5], 'rolling_mean_7': [7.28], 'rolling_std_7': [0.18],
                'day_of_week': [4], 'day': [5]  # 금요일 피크
            }
        }
    ]
    
    # 루프를 돌며 각 시나리오별로 모델 예측 및 TCP 제어 로직을 순차적으로 가동
    for scene in scenarios:
        print(f"\n🎬 {scene['name']}")
        print("-" * 50)
        
        # 딕셔너리 데이터를 데이터프레임으로 변환
        X_next = pd.DataFrame(scene['features'])
        
        # 모델 예측 (로그 스케일 결과)
        log_pred = model.predict(X_next)[0]
        
        # 원래 트래픽 수치(Original Scale)로 복원 (expm1)
        original_pred_traffic = np.expm1(log_pred)
        
        # 예측된 수치를 기반으로 앞서 만든 TCP 동적 제어 함수 호출
        adjust_tcp_settings_by_forecast(original_pred_traffic)
        
    print("\n" + "=" * 60)
    print("✅ 모든 트래픽 시나리오에 대한 동적 제어 벤치마크 테스트가 완료되었습니다.")
    print("=" * 60)