import os
import csv
import shutil
import time
from collections import deque
import numpy as np
import torch

from config import Config
from sac_agent import SACAgent
from replay_buffer import ReplayBuffer, compute_funnel_potential
from server_api import UnrealCommunicationAPI

# 안전장치 및 비행 보조 상수
MAX_EPISODE_STEPS = 1400          # 조심스러운 회피 완주 허용 (20Hz 기준 70초)
TAKEOFF_ASSIST_STEPS = 18         # 시동 직후 이륙 보조 유지 스텝 (약 0.9초)

# 보상 재균형 상수 (전진 유인 강화 + 충돌 공포 완화)
PROGRESS_REWARD_SCALE = 0.05
PROX_PENALTY_SCALE = -0.25
OVERSPEED_PENALTY_SCALE = -0.12
DAMAGE_STEP_PENALTY = -3.0
STEP_TIME_PENALTY = -0.03
SUCCESS_REWARD = 60.0
CRASH_PENALTY = -25.0
ACTOR_FREEZE_STEPS = 2000

# 정체(8초) 및 무진전 맴돌기(12초) 감지 상수
POS_WINDOW_SIZE = 20              # 1초 이동평균 창
IMMOBILE_MOVE_THRESHOLD = 0.015   # 8초간 물리적 끼임/정지 판정
IMMOBILE_TIMEOUT_SEC = 8.0
NO_PROGRESS_MIN_METERS = 20.0     # 12초 내 최단 목표 거리 최소 20m 단축 필수
NO_PROGRESS_TIMEOUT_SEC = 12.0

RESET_HOLD_SEC = 3.5

ALIGN_Y_REWARD_SCALE = 0.22
ALIGN_Z_REWARD_SCALE = 0.40

def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def init_csv_logger(log_dir: str) -> str:
    os.makedirs(log_dir, exist_ok=True)
    csv_path = os.path.join(log_dir, "training_log.csv")
    if not os.path.exists(csv_path):
        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "episode",
                "total_steps",
                "ep_steps",
                "ep_reward",
                "status",
                "epsilon",
                "alpha",
                "qf_loss",
                "pi_loss",
            ])
    return csv_path


def wait_for_initial_state(unreal_api: UnrealCommunicationAPI) -> np.ndarray:
    """새 에피소드의 첫 유효 패킷(done=False)이 들어올 때까지 대기"""
    while True:
        try:
            state, _, done, _ = unreal_api.read_next_state(timeout=2.0)
            if not done:
                return state
        except TimeoutError:
            print("⏳ [대기] UE5 .bin 패킷 대기 중... (인게임 플레이 및 AI 모드 확인)")

def trigger_backspace_reset(unreal_api: UnrealCommunicationAPI, hold_sec: float = RESET_HOLD_SEC):
    """UE5 강제 리셋을 위해 Backspace(Index 7)를 3초 이상 연속 전송 후 해제"""
    zero_action = np.zeros(Config.ACTION_DIM, dtype=np.float32)
    print(f"   🔄 Backspace 홀드 리셋 진행 중 (최대 {hold_sec:.1f}초)...")
    start = time.time()
    last_send = 0.0

    while (time.time() - start) < hold_sec:
        now = time.time()
        if now - last_send >= 0.05:  # 20Hz 주기로 Backspace(Index 7) = 1.0 지속 유지
            unreal_api.send_action(zero_action, ignite=False, reset=True)
            last_send = now

        # 홀드 도중 UE5가 리셋 완료(done=True) 패킷을 보내면 즉시 루프 종료
        try:
            _, _, done, _ = unreal_api.read_next_state(timeout=0.02)
            if done:
                print(f"   ✅ UE5 강제 리셋 완료 감지 ({time.time() - start:.2f}초)")
                break
        except TimeoutError:
            pass

    # Backspace 키 해제(Release) 신호 전송 — 다음 에피소드 오작동 방지
    for _ in range(4):
        unreal_api.send_action(zero_action, ignite=False, reset=False)
        time.sleep(0.05)

    # UE5 리스폰 안정화 대기 후 잔여 .bin 패킷 정리
    time.sleep(0.5)
    unreal_api.clear_bin_files()

def load_success_buffer(npz_path: str, success_memory: ReplayBuffer, max_items: int = 25_000) -> list:
    cache = []
    if not os.path.exists(npz_path):
        return cache
    data = np.load(npz_path)
    for s, a, r, ns, d in zip(
        data["states"][-max_items:],
        data["actions"][-max_items:],
        data["rewards"][-max_items:],
        data["next_states"][-max_items:],
        data["dones"][-max_items:],
    ):
        tr = (s.astype(np.float32), a.astype(np.float32), float(r), ns.astype(np.float32), bool(d))
        success_memory.push(*tr)
        cache.append(tr)
    print(f"⭐ [Success Buffer] 기존 성공 궤적 복원 완료: {len(cache)}스텝")
    return cache


def save_success_buffer(npz_path: str, cache: list):
    if not cache:
        return
    np.savez_compressed(
        npz_path,
        states=np.asarray([t[0] for t in cache], dtype=np.float32),
        actions=np.asarray([t[1] for t in cache], dtype=np.float32),
        rewards=np.asarray([t[2] for t in cache], dtype=np.float32),
        next_states=np.asarray([t[3] for t in cache], dtype=np.float32),
        dones=np.asarray([t[4] for t in cache], dtype=np.float32),
    )

def main():
    set_seed(Config.SEED)
    save_interval = getattr(Config, "SAVE_INTERVAL_EPISODES", 10)
    ignition_delay = getattr(Config, "IGNITION_DELAY_SEC", 1.6)
    updates_per_step = getattr(Config, "UPDATES_PER_STEP", 1)

    print(f"🚀 [Online RL] 드론 AI 실시간 SAC 학습 시작 (Device: {Config.DEVICE})")
    print(f"   State Dim: {Config.STATE_DIM} | Action Dim: {Config.ACTION_DIM} | OSC: {Config.OSC_IP}:{Config.OSC_PORT}")

    # 1. 핵심 모듈 초기화
    agent = SACAgent(state_dim=Config.STATE_DIM, action_dim=Config.ACTION_DIM)
    memory = ReplayBuffer(
        state_dim=Config.STATE_DIM,
        action_dim=Config.ACTION_DIM,
        max_size=Config.BUFFER_CAPACITY,
    )
    unreal_api = UnrealCommunicationAPI(
        bin_dir=Config.BIN_DIR,
        osc_ip=Config.OSC_IP,
        osc_port=Config.OSC_PORT,
        osc_address=Config.OSC_ADDRESS,
    )

    demo_memory = None
    demo_path = os.path.join(Config.BASE_DIR, "demo_data.npz")
    if os.path.exists(demo_path):
        demo_memory = ReplayBuffer(
            state_dim=Config.STATE_DIM,
            action_dim=Config.ACTION_DIM,
            max_size=50_000,
        )
        demo_memory.load_npz(demo_path)  # <-- 반드시 if 블록 안으로 들여쓰기

    success_memory = ReplayBuffer(
        state_dim=Config.STATE_DIM,
        action_dim=Config.ACTION_DIM,
        max_size=25_000,
    )

    success_buf_path = os.path.join(Config.CHECKPOINT_DIR, "success_buffer.npz")
    best_ckpt_file = os.path.join(Config.CHECKPOINT_DIR, "sac_best.pt")
    success_cache = load_success_buffer(success_buf_path, success_memory, max_items=25_000)
    recent_rewards = deque(maxlen=20)
    recent_goals = deque(maxlen=20)
    best_avg_rew = -1e9

    # 2. 통합 체크포인트(sac_checkpoint.pt) 로드
    os.makedirs(Config.CHECKPOINT_DIR, exist_ok=True)
    ckpt_file = os.path.join(Config.CHECKPOINT_DIR, "sac_checkpoint.pt")
    if os.path.exists(ckpt_file):
        agent.load_models(Config.CHECKPOINT_DIR)
        print(f"✅ 기존 체크포인트 로드 완료: {ckpt_file} (Updates: {agent.total_updates}, Eps: {agent.epsilon:.3f})")
    else:
        print(f"⚠️ 저장된 체크포인트가 없어 초기 가중치로 시작합니다. (Eps: {agent.epsilon:.3f})")

    for pg in agent.policy_optim.param_groups:
     pg["lr"] = 3e-5  # LayerNorm 적용 정책 보호 (기존 1e-4 -> 3e-5)

    # 3. 학습 로그 CSV 준비 및 잔여 패킷 정리
    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    csv_path = init_csv_logger(log_dir)
    unreal_api.clear_bin_files()
    print(f"✨ 패킷 폴더 정리 완료 ({Config.BIN_DIR})")
    print("   UE5 플레이(Play)를 누르고 인게임 AI 모드를 활성화해 주세요. (종료: Ctrl + C)\n")

    debug_csv_path = os.path.join(log_dir, "debug_trace.csv")
    debug_f = open(debug_csv_path, mode="w", newline="", encoding="utf-8")
    debug_writer = csv.writer(debug_f)
    debug_writer.writerow([
         "ep", "step", "done", "success", "raw_rew", "shaped_rew",
         "goal_m", "rel_y", "rel_z", "vx", "vy", "vz", "obst_max",
         "act_up", "act_r", "act_fwd", "q_mean", "std_mean", "log_pi", "alpha", "qf_loss",
    ])

    total_steps = 0
    episode_num = 0

    try:
        while True:
            # [에피소드 시작] 첫 유효 상태 수신
            unreal_api.reset_episode_tracker()
            state = wait_for_initial_state(unreal_api)

            episode_steps = 0
            episode_reward = 0.0
            episode_start_time = time.time()
            ignited = False
            post_ignite_steps = 0
            ep_transitions = []

            # 10초 이동 불가 감지용 앵커 상태
            pos_window = deque(maxlen=POS_WINDOW_SIZE)
            anchor_pos = None
            immobile_start_time = None

            best_goal_dist_m = None
            last_progress_time = None
            last_goal_dist_m = float(state[12] * 1100.0)

            last_qf_loss = 0.0
            last_pi_loss = 0.0
            last_alpha = float(agent.log_alpha.exp().item())

            # [1스텝 = 1패킷 실시간 루프]
            while True:
                # 1) 시동 타이밍 체크 (에피소드 시작 1.6초 후 1회 트리거)
                ignite_now = False
                if not ignited and (time.time() - episode_start_time) >= ignition_delay:
                    ignite_now = True
                    ignited = True
                    post_ignite_steps = 0

                # 2) 액션 선택 (워밍업: 완전 랜덤 / 이후: SAC 정책 + Epsilon 탐색)
                if total_steps < Config.WARMUP_STEPS and agent.total_updates == 0:
                    action = np.random.uniform(-1.0, 1.0, size=(Config.ACTION_DIM,)).astype(np.float32)
                else:
                    action = agent.select_action(state, evaluate=False)

                # 시동 직후 초기 이륙 보조 (바닥 즉시 추락 방지)
                if ignited and post_ignite_steps < TAKEOFF_ASSIST_STEPS:
                    action[0] = max(float(action[0]), 0.5)

                # 3축(Up, Right, Fwd) 집중 제어 — Roll/Pitch/Yaw 및 제어 플래그 0 고정
                action[3:] = 0.0

                # 3) UE5로 액션 전송 (자세 회전 잠금 + Backspace 잠금)
                unreal_api.send_action(action, ignite=ignite_now, reset=False, lock_attitude=True)

                # 4) 다음 상태(next_state) 및 보상(reward) 수신
                try:
                    next_state, reward, done, info = unreal_api.read_next_state(timeout=1.5)
                except TimeoutError:
                    print("⚠️ [경고] 비행 중 패킷 수신 지연 — 에피소드를 재동기화합니다.")
                    break
                
                # 4) 다음 상태(next_state) 및 보상(reward) 수신 직후
                raw_reward = float(reward)

                # 5) 보상 재균형 (밀집 전진 보상 + 페널티 완화) 및 정체/무진전/시간초과 판정
                immobile_reset = False
                timeout_reset = False
                reset_reason = ""

                if done:
                    reward = SUCCESS_REWARD if info.get("success", False) else CRASH_PENALTY

                if done:
                    reward = SUCCESS_REWARD if info.get("success", False) else CRASH_PENALTY
                elif ignited and post_ignite_steps > TAKEOFF_ASSIST_STEPS:
                    dx0, dy0, dz0 = state[12] * 1100.0, state[13] * 200.0, state[14] * 200.0
                    dx1, dy1, dz1 = next_state[12] * 1100.0, next_state[13] * 200.0, next_state[14] * 200.0

                    dist0 = float(np.sqrt(dx0 * dx0 + dy0 * dy0 + dz0 * dz0))
                    dist1 = float(np.sqrt(dx1 * dx1 + dy1 * dy1 + dz1 * dz1))
                    progress_3d = dist0 - dist1
                    if abs(progress_3d) > 20.0:
                        progress_3d = 0.0

                    phi0 = float(compute_funnel_potential(dx0, dy0, dz0))
                    phi1 = float(compute_funnel_potential(dx1, dy1, dz1))
                    funnel_bonus = float(np.clip(phi1 - phi0, -3.0, 3.0))

                    obst_now = float(np.max(next_state[35:59]))
                    prox_pen = 0.0
                    overspeed_pen = 0.0
                    if dx1 < 1035.0 and dist1 > 30.0:
                        if obst_now > 0.85:
                            prox_ratio = min((obst_now - 0.85) / 0.15, 1.0)
                            prox_pen = PROX_PENALTY_SCALE * (prox_ratio ** 2)
                        if obst_now > 0.80 and action[2] > 0.5:
                            speed_ratio = min((obst_now - 0.80) / 0.20, 1.0)
                            overspeed_pen = OVERSPEED_PENALTY_SCALE * speed_ratio * (float(action[2]) - 0.5)

                    dmg_pen = DAMAGE_STEP_PENALTY if raw_reward < -0.5 else 0.0

                    reward = (
                        reward
                        + (progress_3d * PROGRESS_REWARD_SCALE)
                        + funnel_bonus
                        + prox_pen
                        + overspeed_pen
                        + dmg_pen
                        + STEP_TIME_PENALTY
                    )

                if ignited:
                    post_ignite_steps += 1
                    if not done and post_ignite_steps > TAKEOFF_ASSIST_STEPS:
                        # (A) 8초 물리적 끼임/정지 감지
                        pos_window.append(next_state[:5])
                        if len(pos_window) == POS_WINDOW_SIZE:
                            curr_pos_mean = np.mean(pos_window, axis=0)
                            if anchor_pos is None:
                                anchor_pos = curr_pos_mean
                                immobile_start_time = time.time()
                            else:
                                displacement = float(np.linalg.norm(curr_pos_mean - anchor_pos))
                                if displacement >= IMMOBILE_MOVE_THRESHOLD:
                                    anchor_pos = curr_pos_mean
                                    immobile_start_time = time.time()
                                elif (time.time() - immobile_start_time) >= IMMOBILE_TIMEOUT_SEC:
                                    immobile_reset = True
                                    reset_reason = f"🧱 8초 정체 리셋 (Δ={displacement:.4f})"
                                    reward = CRASH_PENALTY

                        # (B) 12초 무진전 맴돌기 감지 (출발지 근처 좌우/상하 버티기 차단)
                        if not immobile_reset:
                            curr_goal_dist_m = float(
                                np.sqrt(
                                    (next_state[12] * 1100.0) ** 2
                                    + (next_state[13] * 200.0) ** 2
                                    + (next_state[14] * 200.0) ** 2
                                )
                            )

                            if best_goal_dist_m is None:
                                best_goal_dist_m = curr_goal_dist_m
                                last_progress_time = time.time()
                            elif (best_goal_dist_m - curr_goal_dist_m) >= NO_PROGRESS_MIN_METERS:
                                best_goal_dist_m = curr_goal_dist_m
                                last_progress_time = time.time()
                            elif (time.time() - last_progress_time) >= NO_PROGRESS_TIMEOUT_SEC:
                                immobile_reset = True
                                reset_reason = f"🧱 12초 무진전 리셋 (최단:{best_goal_dist_m:.0f}m)"
                                reward = CRASH_PENALTY

                        # (C) 70초 시간초과 감지
                        if not immobile_reset and (episode_steps + 1 >= MAX_EPISODE_STEPS):
                            timeout_reset = True
                            reset_reason = "⏱️ 70초 시간초과 리셋"
                            reward = CRASH_PENALTY

                # 5-2) 텔레메트리 및 이상 감지 경보
                curr_goal_m = float(next_state[12] * 1100.0)
                delta_goal_m = curr_goal_m - last_goal_dist_m
                obst_max = float(np.max(next_state[35:59]))

                if not done and ignited and abs(delta_goal_m) > 50.0:
                    print(
                        f"   🚨 [JUMP] Ep {episode_num + 1} step {episode_steps + 1} | "
                        f"Goal {last_goal_dist_m:.1f}m -> {curr_goal_m:.1f}m | "
                        f"raw_r={raw_reward:.2f} | relYZ=({next_state[13]:+.2f},{next_state[14]:+.2f}) | obst={obst_max:.2f}"
                    )

                if done and last_goal_dist_m < 30.0:
                    print(
                        f"   🚨 [NEAR-GOAL END] Ep {episode_num + 1} step {episode_steps + 1} | "
                        f"Goal={last_goal_dist_m:.1f}m | success={info.get('success')} | "
                        f"raw_r={raw_reward:.2f} | info={info}"
                    )

                if not done:
                    last_goal_dist_m = curr_goal_m
                    if (episode_steps + 1) % 80 == 0:
                        print(
                            f"   [Ep {episode_num + 1:04d} step {episode_steps + 1:4d}] "
                            f"Goal:{last_goal_dist_m:5.0f}m | relYZ:({next_state[13]:+.2f},{next_state[14]:+.2f}) | "
                            f"obst:{obst_max:.2f} | act[Up,R,Fwd]=[{action[0]:+.2f},{action[1]:+.2f},{action[2]:+.2f}]"
                        )

                dbg = agent.last_debug
                debug_writer.writerow([
                    episode_num + 1, episode_steps + 1, int(done), int(info.get("success", False)),
                    round(raw_reward, 4), round(float(reward), 4),
                    round(curr_goal_m, 2), round(float(next_state[13]), 3), round(float(next_state[14]), 3),
                    round(float(next_state[5]), 3), round(float(next_state[6]), 3), round(float(next_state[7]), 3),
                    round(obst_max, 3),
                    round(float(action[0]), 3), round(float(action[1]), 3), round(float(action[2]), 3),
                    round(dbg["q_mean"], 2), round(dbg["std_mean"], 3), round(dbg["log_pi"], 2),
                    round(last_alpha, 4), round(last_qf_loss, 4),
                ])

                force_reset = immobile_reset or timeout_reset
                episode_end = done or force_reset
                buffer_done = episode_end

                # 6) 리플레이 버퍼 적재
                memory.push(state, action, reward, next_state, buffer_done)
                ep_transitions.append((state.copy(), action.copy(), float(reward), next_state.copy(), buffer_done))
                total_steps += 1
                episode_steps += 1
                episode_reward += reward

                 # 7) 워밍업 이후 SAC 신경망 업데이트 (Actor 해제 후 3,000스텝에 걸쳐 sac_weight 점진 상승)
                if (total_steps >= Config.WARMUP_STEPS or agent.total_updates > 0) and len(memory) >= Config.BATCH_SIZE:
                     allow_actor_update = (total_steps >= ACTOR_FREEZE_STEPS)
                     sac_ramp = min(1.0, max(0.0, (total_steps - ACTOR_FREEZE_STEPS) / 3000.0))
                     curr_sac_weight = 0.25 * sac_ramp
                     for u in range(updates_per_step):
                         last_qf_loss, last_pi_loss, _, last_alpha = agent.update_parameters(
                             memory,
                             Config.BATCH_SIZE,
                             update_actor=(allow_actor_update and u == 0),
                             demo_memory=demo_memory,
                             success_memory=success_memory,
                             sac_weight=curr_sac_weight,
                             bc_weight=1.5,
                        )

                # 8) 에피소드 종료 처리 또는 다음 스텝 승계
                if episode_end:
                    if force_reset:
                        trigger_backspace_reset(unreal_api, hold_sec=RESET_HOLD_SEC)

                    episode_num += 1
                    agent.update_epsilon()

                    is_success = (not force_reset) and bool(info.get("success", False))
                    if force_reset:
                        status = reset_reason
                    elif is_success:
                        status = "🎯 목표 도달"
                        for tr in ep_transitions:
                            success_memory.push(*tr)
                            success_cache.append(tr)
                        if len(success_cache) > 25_000:
                            success_cache = success_cache[-25_000:]
                        save_success_buffer(success_buf_path, success_cache)
                        print(f"   ⭐ [Success Buffer] 성공 궤적 저장 (+{len(ep_transitions)}스텝, 누적: {len(success_cache)}스텝)")
                    else:
                        status = "💥 충돌/종료"

                    recent_rewards.append(episode_reward)
                    recent_goals.append(1 if is_success else 0)

                    goal_dist_m = last_goal_dist_m
                    dbg = agent.last_debug
                    print(
                        f"[Ep {episode_num:04d}] {status} | "
                        f"Steps: {episode_steps:4d} (Total: {total_steps:6d}) | "
                        f"Goal: {goal_dist_m:5.0f}m | EpReward: {episode_reward:7.2f} | "
                        f"Q: {dbg['q_mean']:5.2f} | QLoss: {last_qf_loss:6.3f} | Alpha: {last_alpha:.3f}"
                    )

                    with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            episode_num,
                            total_steps,
                            episode_steps,
                            round(episode_reward, 4),
                            status,
                            round(agent.epsilon, 4),
                            round(last_alpha, 4),
                            round(last_qf_loss, 4),
                            round(last_pi_loss, 4),
                        ])
                    debug_f.flush()

                    debug_f.flush()

                    if len(recent_rewards) >= 10:
                        avg_rew_20 = float(np.mean(recent_rewards))
                        goal_rate_20 = 100.0 * float(np.mean(recent_goals))
                        if avg_rew_20 > best_avg_rew:
                            best_avg_rew = avg_rew_20
                            agent.save_models(Config.CHECKPOINT_DIR)
                            shutil.copy2(ckpt_file, best_ckpt_file)
                            print(f"🏆 [Best Model 갱신] 최근 {len(recent_rewards)}판 평균보상: {avg_rew_20:.2f} (골인율 {goal_rate_20:.1f}%) -> {best_ckpt_file}")

                    if episode_num % save_interval == 0:
                        agent.save_models(Config.CHECKPOINT_DIR)
                        print(f"💾 [Ep {episode_num:04d}] 체크포인트 저장 완료 -> {ckpt_file}")

                    break
                else:
                    state = next_state

    except KeyboardInterrupt:
        print("\n🛑 사용자에 의해 학습이 중단되었습니다.")
        agent.save_models(Config.CHECKPOINT_DIR)
        print(f"💾 중단 시점 모델 저장 완료 -> {ckpt_file}")
    finally:
        debug_f.close()


if __name__ == "__main__":
    main()