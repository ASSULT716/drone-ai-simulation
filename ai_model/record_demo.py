import os
import time
import ctypes
import numpy as np

from config import Config
from server_api import UnrealCommunicationAPI

# True면 목표 도달(done_code=1) 에피소드만 저장, False면 모든 에피소드 저장
SAVE_ONLY_SUCCESS = True
DEMO_PATH = os.path.join(Config.BASE_DIR, "demo_data.npz")

# Windows Virtual-Key Codes
VK_W, VK_S = 0x57, 0x53
VK_A, VK_D = 0x41, 0x44
VK_Q, VK_E = 0x51, 0x45
VK_C, VK_SPACE = 0x43, 0x20
VK_LEFT, VK_UP, VK_RIGHT, VK_DOWN = 0x25, 0x26, 0x27, 0x28
VK_1 = 0x31
VK_BACK = 0x08
VK_F9 = 0x78


def is_pressed(vk_code: int) -> bool:
    return (ctypes.windll.user32.GetAsyncKeyState(vk_code) & 0x8000) != 0


def read_keyboard_action():
    """현재 눌린 키를 8차원 액션으로 변환"""
    action = np.zeros(Config.ACTION_DIM, dtype=np.float32)

    # Index 0: Move Up (Space / C)
    if is_pressed(VK_SPACE):
        action[0] += 1.0
    if is_pressed(VK_C):
        action[0] -= 1.0

    # Index 1: Move Right (D / A)
    if is_pressed(VK_D):
        action[1] += 1.0
    if is_pressed(VK_A):
        action[1] -= 1.0

    # Index 2: Move Forward (W / S)
    if is_pressed(VK_W):
        action[2] += 1.0
    if is_pressed(VK_S):
        action[2] -= 1.0

    # Index 3: Roll (E / Q)
    if is_pressed(VK_E):
        action[3] += 1.0
    if is_pressed(VK_Q):
        action[3] -= 1.0

    # Index 4: Pitch (Up / Down)
    if is_pressed(VK_UP):
        action[4] += 1.0
    if is_pressed(VK_DOWN):
        action[4] -= 1.0

    # Index 5: Yaw (Right / Left)
    if is_pressed(VK_RIGHT):
        action[5] += 1.0
    if is_pressed(VK_LEFT):
        action[5] -= 1.0

    ignite = is_pressed(VK_1)
    reset = is_pressed(VK_BACK)
    if ignite:
        action[6] = 1.0

    return action, ignite, reset


def save_or_append_npz(path: str, transitions: list):
    """수집된 (s, a, r, ns, done) 리스트를 demo_data.npz에 누적 저장"""
    new_s = np.asarray([t[0] for t in transitions], dtype=np.float32)
    new_a = np.asarray([t[1] for t in transitions], dtype=np.float32)
    new_r = np.asarray([t[2] for t in transitions], dtype=np.float32)
    new_ns = np.asarray([t[3] for t in transitions], dtype=np.float32)
    new_d = np.asarray([t[4] for t in transitions], dtype=np.float32)

    if os.path.exists(path):
        old = np.load(path)
        new_s = np.concatenate([old["states"], new_s], axis=0)
        new_a = np.concatenate([old["actions"], new_a], axis=0)
        new_r = np.concatenate([old["rewards"], new_r], axis=0)
        new_ns = np.concatenate([old["next_states"], new_ns], axis=0)
        new_d = np.concatenate([old["dones"], new_d], axis=0)

    np.savez_compressed(
        path,
        states=new_s,
        actions=new_a,
        rewards=new_r,
        next_states=new_ns,
        dones=new_d,
    )
    print(f"💾 저장 완료 -> {path} (누적 총 {len(new_s)} 스텝)")


def wait_initial_state(api: UnrealCommunicationAPI) -> np.ndarray:
    while True:
        if is_pressed(VK_F9):
            raise KeyboardInterrupt
        try:
            state, _, done, _ = api.read_next_state(timeout=1.0)
            if not done:
                return state
        except TimeoutError:
            print("⏳ UE5 .bin 패킷 대기 중... (플레이 및 AI 모드 확인)")


def main():
    api = UnrealCommunicationAPI()
    api.clear_bin_files()

    print("🎮 [Demo Recorder] 사람 조종 시범 데이터 녹화 시작")
    print("   키 안내: 1(시동) | W/S(전후) | A/D(좌우) | Space/C(상하) | Q/E(Roll) | 방향키(Pitch/Yaw)")
    print("   리셋: Backspace(3초 홀드) | 종료: F9 또는 Ctrl+C")
    print(f"   저장 조건: {'성공 에피소드만 저장' if SAVE_ONLY_SUCCESS else '모든 에피소드 저장'}\n")

    ep_count = 0
    saved_ep_count = 0

    try:
        while True:
            api.reset_episode_tracker()
            state = wait_initial_state(api)

            ep_transitions = []
            ep_reward = 0.0
            recording_active = False
            print(f"▶️ [Ep {ep_count + 1}] 준비 완료 — '1' 키를 눌러 시동을 걸고 비행하세요.")

            while True:
                if is_pressed(VK_F9):
                    raise KeyboardInterrupt

                action, ignite, reset = read_keyboard_action()
                if ignite or np.any(action[:6] != 0.0):
                    recording_active = True

                api.send_action(action, ignite=ignite, reset=reset)

                try:
                    next_state, reward, done, info = api.read_next_state(timeout=1.5)
                except TimeoutError:
                    print("⚠️ 패킷 지연 — 에피소드 재동기화")
                    break

                # 백스페이스 리셋 중인 프레임은 데이터 오염 방지를 위해 제외
                if recording_active and not reset:
                    clean_action = action.copy()
                    clean_action[7] = 0.0
                    ep_transitions.append((state, clean_action, reward, next_state, float(done)))
                    ep_reward += reward

                if done:
                    ep_count += 1
                    success = info.get("success", False)
                    status = "🎯 목표 도달" if success else f"💥 종료(code={info.get('done_code')})"
                    print(f"[Ep {ep_count:03d}] {status} | 기록 스텝: {len(ep_transitions)} | EpReward: {ep_reward:.2f}")

                    if len(ep_transitions) > 10 and (success or not SAVE_ONLY_SUCCESS):
                        save_or_append_npz(DEMO_PATH, ep_transitions)
                        saved_ep_count += 1
                    else:
                        print("   ⏭️ 실패/단기 에피소드이므로 저장하지 않고 건너뜁니다.")
                    break

                state = next_state

    except KeyboardInterrupt:
        print(f"\n🛑 녹화 종료 (총 저장 성공 에피소드: {saved_ep_count}회)")


if __name__ == "__main__":
    main()