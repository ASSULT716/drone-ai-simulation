import os
import glob
import time
import struct
import numpy as np
from pythonosc.udp_client import SimpleUDPClient
from config import Config


class UnrealCommunicationAPI:
    def __init__(
        self,
        bin_dir: str = Config.BIN_DIR,
        osc_ip: str = Config.OSC_IP,
        osc_port: int = Config.OSC_PORT,
        osc_address: str = Config.OSC_ADDRESS,
    ):
        self.bin_dir = bin_dir
        self.osc_address = osc_address
        self.client = SimpleUDPClient(osc_ip, osc_port)

        os.makedirs(self.bin_dir, exist_ok=True)

        # 보상 차분(Delta) 계산용 상태 추적 변수
        self.prev_raw_reward = None
        self.prev_step = None
        self.reset_flag = True  # 첫 스텝 또는 에피소드 종료 직후 True

    def clear_bin_files(self):
        """시작 또는 에피소드 리셋 시 잔여 .bin 패킷 정리"""
        for file_path in glob.glob(os.path.join(self.bin_dir, "*.bin")):
            try:
                os.remove(file_path)
            except OSError:
                pass

    def reset_episode_tracker(self):
        """에피소드 시작/리셋 시 보상 차분 기준점 초기화"""
        self.reset_flag = True
        self.prev_step = None

    def send_action(
        self,
        action: np.ndarray,
        ignite: bool = False,
        reset: bool = False,
        lock_attitude: bool = False,
    ):
        """
        8차원 액션을 UE5 OSC 서버(7000번 포트)로 전송
        action 순서: [Move Up, Move Right, Move Forward, Input Roll, Pitch, Yaw, Pressing 1, Is Pressing Backspace]
        """
        action_arr = np.clip(np.asarray(action[: Config.ACTION_DIM], dtype=np.float32), -1.0, 1.0)
        action_list = [float(x) for x in action_arr]

        # 0. 자세 회전축(Roll, Pitch, Yaw) 잠금 — 3축(Up, Right, Fwd) 집중 학습 시 기수 이탈 방지
        if lock_attitude:
            action_list[3] = 0.0
            action_list[4] = 0.0
            action_list[5] = 0.0

        # 1. 엔진 시동 (Index 6: Pressing 1) 잠금 — 오직 ignite=True일 때만 허용
        action_list[6] = 1.0 if ignite else 0.0

        # 2. 강제 리셋 (Index 7: Backspace) 잠금 — 오직 reset=True일 때만 허용
        action_list[7] = 1.0 if reset else 0.0

        self.client.send_message(self.osc_address, action_list)

    def send_ignition(self, throttle_up: float = 0.5):
        """시동(Pressing 1 = 1.0) 및 초기 상승 액션 전송"""
        ignition_action = np.zeros(Config.ACTION_DIM, dtype=np.float32)
        ignition_action[0] = float(throttle_up)
        self.send_action(ignition_action, ignite=True, reset=False)

    def send_reset_key(self):
        """백스페이스(Index 7) 강제 리셋 신호 전송"""
        self.send_action(np.zeros(Config.ACTION_DIM, dtype=np.float32), ignite=False, reset=True)

    @staticmethod
    def _normalize_state(raw_state: np.ndarray) -> np.ndarray:
        """59차원 상태 벡터를 물리 단위에 맞게 채널별 정규화"""
        raw_state = np.nan_to_num(raw_state, nan=0.0, posinf=40000.0, neginf=-40000.0)
        state = np.zeros(Config.STATE_DIM, dtype=np.float32)

        # 0~4: 맵 경계 거리 (원본 최대 ~75,000 cm)
        state[0:5] = np.clip(raw_state[0:5] / 80000.0, -1.0, 1.0)
        # 5~7: 3축 속도 Vx, Vy, Vz (원본 최대 ~3,750 cm/s)
        state[5:8] = np.clip(raw_state[5:8] / 4000.0, -1.0, 1.0)
        # 8~10: 기체 자세 각도 Roll, Pitch, Yaw (-180 ~ +180 deg)
        state[8:11] = np.clip(raw_state[8:11] / 180.0, -1.0, 1.0)
        # 11: 고도/근거리 센서 (원본 최대 5,000 cm)
        state[11] = np.clip(raw_state[11] / 5000.0, -1.0, 1.0)
        # 12: 목표물 잔여 거리 (원본 최대 ~105,500 cm)
        state[12] = np.clip(raw_state[12] / 110000.0, -1.0, 1.0)
        # 13~14: 목표물 상대 오프셋 (원본 ±20,000 cm)
        state[13:15] = np.clip(raw_state[13:15] / 20000.0, -1.0, 1.0)
        # 15~34: 이미 정규화된 방향/플래그(15~18) 및 예비 채널(19~34)
        state[15:35] = np.clip(raw_state[15:35], -1.0, 1.0)
        # 35~58: 24방향 장애물 근접도 (150m 이상=0.0 안전, 가까울수록 1.0 위험)
        state[35:59] = 1.0 - np.clip(raw_state[35:59] / 15000.0, 0.0, 1.0)

        # dev 환경과 시범 데이터 간 맵 경계(1, 3) 및 스폰 Yaw(10) 불일치 차단
        state[1] = 0.0
        state[3] = 0.0
        state[10] = 0.0

        return state

    def read_next_state(self, timeout: float = Config.READ_TIMEOUT):
        """
        최신 .bin 파일(62 floats = 248 bytes 또는 dev 64 floats = 256 bytes)을 읽어 정규화 후 삭제.
        반환값: (state[59], scaled_reward(float), done(bool), info(dict))
        """
        valid_bytes = (Config.PACKET_FLOATS * 4, 256)  # 248B(62f) 구버전 + 256B(64f) dev 호환
        start_time = time.time()

        while True:
            if timeout is not None and (time.time() - start_time) > timeout:
                raise TimeoutError(
                    f"[Timeout] {timeout}초 동안 UE5 .bin 패킷이 수신되지 않았습니다: {self.bin_dir}"
                )

            bin_files = glob.glob(os.path.join(self.bin_dir, "*.bin"))
            if not bin_files:
                time.sleep(Config.POLL_INTERVAL)
                continue

            # 가장 최근 생성된 파일 선택 및 이전 잔여 파일 정리
            bin_files.sort(key=os.path.getmtime)
            latest_file = bin_files[-1]
            for stale_file in bin_files[:-1]:
                try:
                    os.remove(stale_file)
                except OSError:
                    pass

            try:
                file_size = os.path.getsize(latest_file)
                if file_size not in valid_bytes:
                    time.sleep(0.001)
                    continue

                with open(latest_file, "rb") as f:
                    data = f.read(file_size)

                if len(data) != file_size:
                    continue

                os.remove(latest_file)
            except (OSError, PermissionError):
                time.sleep(0.001)
                continue

            num_floats = file_size // 4
            raw = struct.unpack(f"<{num_floats}f", data)

            current_step = int(round(raw[0]))
            done_code = int(round(raw[1]))
            raw_reward = float(raw[2])

            # 1. 상태 벡터 추출 (64f 패킷은 [23:25] 2개 추가 필드를 제외하고 라이다 [40:64]를 기존 59D 위치로 정렬)
            if num_floats == 64:
                raw_state = np.asarray(
                    list(raw[3:22]) + [raw[22]] + list(raw[25:40]) + list(raw[40:64]),
                    dtype=np.float32,
                )
            else:
                raw_state = np.asarray(raw[3 : 3 + Config.STATE_DIM], dtype=np.float32)

            state = self._normalize_state(raw_state)

            # 2. 누적 보상 -> 순수 스텝 보상(Delta) 변환
            delta_steps = 0
            if self.reset_flag or self.prev_raw_reward is None:
                step_reward = 0.0
                self.reset_flag = False
            elif self.prev_step is not None and current_step < self.prev_step:
                step_reward = 0.0
            else:
                step_reward = raw_reward - self.prev_raw_reward
                if self.prev_step is not None and current_step > self.prev_step:
                    delta_steps = min(current_step - self.prev_step, 20)

            self.prev_raw_reward = raw_reward
            self.prev_step = current_step

            # 3. 종료 판정: UE5 Done State(1~3) 또는 대형 충돌/성공 보상 스파이크 감지
            is_crash_spike = step_reward <= -Config.DONE_REWARD_THRESHOLD
            is_success_spike = step_reward >= Config.DONE_REWARD_THRESHOLD
            done = (done_code in (1, 2, 3)) or is_crash_spike or is_success_spike
            success = (done_code == 1) or is_success_spike

            # 3-1. dev(64f) UE5의 스텝당 -16.0 시간 페널티 상쇄 보정 (종료 스파이크 제외)
            if num_floats == 64 and not done and delta_steps > 0:
                step_reward += 16.0 * delta_steps

            if done:
                self.reset_flag = True

            scaled_reward = float(
                np.clip(
                    step_reward * Config.REWARD_SCALE,
                    -Config.MAX_STEP_REWARD_CLIP,
                    Config.MAX_STEP_REWARD_CLIP,
                )
            )

            info = {
                "step": current_step,
                "done_code": done_code,
                "raw_reward": raw_reward,
                "raw_step_reward": step_reward,
                "success": success,
            }
            return state, scaled_reward, done, info