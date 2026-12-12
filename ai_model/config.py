import os
import torch


class Config:
    # 1. 경로 설정 (ai_model 기준 상위 data/RL_Data/Tutorial/Packet)
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    BIN_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "data", "RL_Data", "Tutorial", "Packet"))
    CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")

    # 2. 네트워크 / OSC 통신 설정
    OSC_IP = "127.0.0.1"
    OSC_PORT = 7000
    OSC_ADDRESS = "/drone/input"
    PACKET_FLOATS = 62            # 총 62개 float (248 bytes)
    POLL_INTERVAL = 0.005         # .bin 폴링 주기 (5ms, 20Hz 수신 대응)
    READ_TIMEOUT = 5.0            # 패킷 대기 타임아웃 (초)

    # 3. 환경 입출력 차원 (UE5 확정 스펙)
    STATE_DIM = 59                # raw[3:62]
    ACTION_DIM = 8                # [MoveUp, MoveRight, MoveForward, Roll, Pitch, Yaw, Pressing1, Backspace]
    STATE_NORM_SCALE = 1000.0     # 상태 벡터 정규화 분모 ([-1.0, 1.0] 클리핑)

    # 4. 보상 스케일링 & 종료 판정 안전장치
    REWARD_SCALE = 0.01           # 큰 보상 스케일(+5000 / -5000) 안정화 계수
    MAX_STEP_REWARD_CLIP = 60.0   # 스케일링 후 극단적 이상치 클리핑
    DONE_REWARD_THRESHOLD = 1000.0  # raw_step_reward 절댓값이 이 이상이면 충돌/목표도달 종료로 판정

    # 5. 드론 제어 보조 (자동 시동 & 저장 주기)
    IGNITION_DELAY_SEC = 1.6      # 에피소드 시작 후 시동(Pressing 1) 트리거 대기 시간
    SAVE_INTERVAL_EPISODES = 10   # 체크포인트 자동 저장 주기 (에피소드 단위)

    # 6. SAC 하이퍼파라미터
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    SEED = 42
    HIDDEN_DIM = 256
    LR_ACTOR = 3e-4
    LR_CRITIC = 3e-4
    LR_ALPHA = 1e-4
    GAMMA = 0.99
    TAU = 0.005
    BATCH_SIZE = 256
    BUFFER_CAPACITY = 200_000
    WARMUP_STEPS = 1_000          # 초기 랜덤 탐색 스텝
    UPDATES_PER_STEP = 1

    # 7. 탐색(Exploration) & Mode Collapse 방지
    INIT_ALPHA = 0.2
    AUTO_ENTROPY_TUNING = True
    EPSILON_START = 0.30
    EPSILON_END = 0.02
    EPSILON_DECAY = 0.99