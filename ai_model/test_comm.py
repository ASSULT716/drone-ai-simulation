import time
import numpy as np
from server_api import UnrealCommunicationAPI

BIN_DIR = r"c:\Users\jjang\OneDrive\바탕 화면\Project\drone-ai-simulation\data\RL_Data\Tutorial\Packet"

if __name__ == "__main__":
    api = UnrealCommunicationAPI(bin_dir=BIN_DIR, osc_ip="127.0.0.1", osc_port=7000)
    api.clear_bin_files()
    print("=== 기존 .bin 파일 정리 완료 ===")
    print("UE5에서 플레이(Play)를 누르세요. (종료: Ctrl + C)")

    start_time = None
    ignited = False

    while True:
        try:
            state, reward, done, info = api.read_next_state(timeout=0.1)
        except TimeoutError:
            continue

        if start_time is None:
            start_time = time.time()

        print(f"[수신] Step: {info['step']} | ScaledReward: {reward:.4f} | Done: {done} | State[:3]: {state[:3]}")

        # 1.6초 후 1회 시동 트리거, 이후 상승(Move Up = 1.0) 전송
        if not ignited and (time.time() - start_time) >= 1.6:
            api.send_ignition(throttle_up=1.0)
            ignited = True
            print(">>> 엔진 시동(Pressing 1) 신호 전송 완료")
        else:
            up_action = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            api.send_action(up_action)

        # 에피소드 종료 시 타이머 초기화
        if done:
            api.reset_episode_tracker()
            start_time = None
            ignited = False