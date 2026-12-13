import os
import numpy as np
import torch
import torch.nn.functional as F

from config import Config
from replay_buffer import ReplayBuffer
from sac_agent import SACAgent

DEMO_PATH = os.path.join(Config.BASE_DIR, "demo_data.npz")
BC_EPOCHS = 300
MIN_SAVE_EPOCH = 25          # 미학습 초기 에폭(예: Epoch 7) 오선택 방지
BC_BATCH_SIZE = 128
CRITIC_WARMUP_STEPS = 1500  # 기존 500 -> 1500 (tau=0.005 기준 gamma=0.99 가치 전파 확보)
TARGET_BC_LOG_STD = -2.5
POST_BC_ALPHA = 0.015       # 기존 0.05 -> 0.015 (alpha*log_pi가 스텝 보상을 상쇄하는 현상 제거)
POST_BC_EPSILON = 0.02


def compute_weighted_bc_loss(pred_6d: torch.Tensor, target_6d: torch.Tensor, states_clean: torch.Tensor) -> torch.Tensor:
    """회피 구간(Up/Right/감속)에 높은 가중치를 부여한 6축 BC 손실"""
    # 축별 가중치: [Up, Right, Fwd, Roll, Pitch, Yaw]
    axis_weights = torch.tensor([2.0, 3.5, 1.5, 0.5, 0.5, 0.5], device=pred_6d.device)

    obst_max = states_clean[:, 35:59].max(dim=1).values
    is_dodge = (target_6d[:, 1].abs() > 0.3) | (target_6d[:, 0].abs() > 0.3)
    is_brake = (obst_max > 0.5) & (target_6d[:, 2] < 0.5)

    sample_weights = torch.ones(len(pred_6d), device=pred_6d.device)
    sample_weights = torch.where(is_brake, torch.full_like(sample_weights, 3.0), sample_weights)
    sample_weights = torch.where(is_dodge, torch.full_like(sample_weights, 5.0), sample_weights)

    sq_err = (pred_6d - target_6d).pow(2) * axis_weights
    per_sample_loss = sq_err.mean(dim=1)
    return (per_sample_loss * sample_weights).mean()


def main():
    if not os.path.exists(DEMO_PATH):
        raise FileNotFoundError(f"시범 데이터 파일이 없습니다: {DEMO_PATH}")

    data = np.load(DEMO_PATH)
    states = torch.from_numpy(data["states"].astype(np.float32)).to(Config.DEVICE)
    actions = torch.from_numpy(data["actions"].astype(np.float32)).to(Config.DEVICE)
    num_samples = len(states)

    print(f"📦 시범 데이터 로드 완료: {DEMO_PATH} ({num_samples} 스텝)")
    obst_active = (states[:, 35:59].max(dim=1).values > 0.01).float().mean().item() * 100.0
    print(f"   📡 150m 이내 장애물 감지 활성 비율: {obst_active:.1f}% | 최대 근접도: {states[:, 35:59].max().item():.3f}")

    agent = SACAgent(state_dim=Config.STATE_DIM, action_dim=Config.ACTION_DIM)

    # 1. Phase 1: Actor Behavioral Cloning (좌표 암기 차단 + 회피 가중치 학습)
    split_idx = int(num_samples * 0.8)
    train_s, val_s = states[:split_idx], states[split_idx:]
    train_a, val_a = actions[:split_idx], actions[split_idx:]
    n_train = len(train_s)

    # 검증셋 내 실제 장애물 회피 프레임 마스크
    val_obst_max = val_s[:, 35:59].max(dim=1).values
    val_dodge_mask = ((val_a[:, 1].abs() > 0.3) | (val_a[:, 0] > 0.3)) & (val_obst_max > 0.4)

    bc_optim = torch.optim.Adam(agent.policy.parameters(), lr=3e-4, weight_decay=5e-4)

    train_s[:, [1, 3, 10]] = 0.0
    val_s[:, [1, 3, 10]] = 0.0

    print(
        f"\n🧠 [Phase 1] Weighted BC 시작 (Train: {n_train} | "
        f"Val: {len(val_s)}, Val 회피 스텝: {int(val_dodge_mask.sum().item())})..."# 6)
    )
    batch_size = min(BC_BATCH_SIZE, n_train)
    best_val_score = float("inf")
    best_val_all = float("inf")
    best_val_dodge = float("inf")
    best_policy_state = None
    best_epoch = 0

    for epoch in range(1, BC_EPOCHS + 1):
        perm = torch.randperm(n_train, device=Config.DEVICE)
        epoch_bc = 0.0
        n_batches = 0

        agent.policy.train()
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            s_clean = train_s[idx]
            a_b = train_a[idx]

            # 좌표(0:4)·속도(5:8)·진행거리(12) 흔들기 -> 장애물 레이(35:59) 의존 강제
            noise = 0.005 * torch.randn_like(s_clean)
            noise[:, 0:4] = 0.35 * torch.randn_like(s_clean[:, 0:4])
            noise[:, 5:8] = 0.08 * torch.randn_like(s_clean[:, 5:8])
            noise[:, 12] = 0.01 * torch.randn_like(s_clean[:, 12])
            noise[:, 13:15] = 0.005 * torch.randn_like(s_clean[:, 13:15])
            s_b = torch.clamp(s_clean + noise, -1.0, 1.0)

            mean, log_std = agent.policy(s_b)
            pred_action = torch.tanh(mean)

            bc_loss = compute_weighted_bc_loss(pred_action[:, :6], a_b[:, :6], s_clean) + 0.1 * F.mse_loss(
                pred_action[:, 6:], torch.zeros_like(pred_action[:, 6:])
            )
            std_loss = F.mse_loss(log_std, torch.full_like(log_std, TARGET_BC_LOG_STD))
            loss = bc_loss + 0.1 * std_loss

            bc_optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.policy.parameters(), 1.0)
            bc_optim.step()

            epoch_bc += bc_loss.item()
            n_batches += 1

        # 미학습 맵(Validation) 평가: 전체 오차 + 회피 스텝 오차 분리 측정
        agent.policy.eval()
        with torch.no_grad():
            val_mean, _ = agent.policy(val_s)
            val_pred = torch.tanh(val_mean)
            val_all_mse = F.mse_loss(val_pred[:, :6], val_a[:, :6]).item()
            if val_dodge_mask.any():
                val_dodge_mse = F.mse_loss(val_pred[val_dodge_mask, :3], val_a[val_dodge_mask, :3]).item()
            else:
                val_dodge_mse = val_all_mse

            val_score = val_all_mse + 0.5 * val_dodge_mse

        if epoch >= MIN_SAVE_EPOCH and val_score < best_val_score:
            best_val_score = val_score
            best_val_all = val_all_mse
            best_val_dodge = val_dodge_mse
            best_epoch = epoch
            best_policy_state = {k: v.detach().cpu().clone() for k, v in agent.policy.state_dict().items()}

        if epoch == 1 or epoch % 50 == 0 or epoch == BC_EPOCHS:
            print(
                f"   Epoch {epoch:3d}/{BC_EPOCHS} | Train W-Loss: {epoch_bc / n_batches:.5f} | "
                f"Val All: {val_all_mse:.5f} | Val Dodge(3D): {val_dodge_mse:.5f}"
            )

    if best_policy_state is not None:
        agent.policy.load_state_dict({k: v.to(Config.DEVICE) for k, v in best_policy_state.items()})
        print(
            f"🏆 최적 일반화 가중치 복원 완료 (Best Epoch: {best_epoch}, "
            f"Val All: {best_val_all:.5f}, Val Dodge: {best_val_dodge:.5f})"
        )

    # 2. Phase 2: Critic Warm-up
    with torch.no_grad():
        agent.log_alpha.fill_(np.log(POST_BC_ALPHA))

    print(f"\n🔥 [Phase 2] Critic Warm-up 시작 ({CRITIC_WARMUP_STEPS} Steps)...")
    memory = ReplayBuffer(
        state_dim=Config.STATE_DIM,
        action_dim=Config.ACTION_DIM,
        max_size=max(Config.BUFFER_CAPACITY, num_samples + 10_000),
    )
    memory.load_npz(DEMO_PATH)
    c_batch = min(Config.BATCH_SIZE, len(memory))

    for step in range(1, CRITIC_WARMUP_STEPS + 1):
        s_b, a_b, r_b, ns_b, m_b = memory.sample(c_batch)
        with torch.no_grad():
         next_a, next_log_pi, _ = agent.policy.sample(ns_b, active_dims=agent.active_action_dim)
         q1_next, q2_next = agent.critic_target(ns_b, next_a)
         alpha = agent.log_alpha.exp().detach()
         min_q_next = torch.min(q1_next, q2_next) - alpha * next_log_pi
         target_q = torch.clamp(r_b + m_b * agent.gamma * min_q_next, min=-50.0, max=150.0)

        q1, q2 = agent.critic(s_b, a_b)
        qf_loss = F.smooth_l1_loss(q1, target_q) + F.smooth_l1_loss(q2, target_q)

        rand_a = torch.zeros_like(a_b)
        rand_a[:, : agent.active_action_dim] = torch.empty(
            (a_b.shape[0], agent.active_action_dim), device=Config.DEVICE
        ).uniform_(-1.0, 1.0)
        q1_r, q2_r = agent.critic(s_b, rand_a)
        ood_pen = (
             F.relu(q1_r - q1.detach()).pow(2).mean()
             + F.relu(q2_r - q2.detach()).pow(2).mean()
         )
        qf_loss = qf_loss + 0.05 * ood_pen

        agent.critic_optim.zero_grad()
        qf_loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.critic.parameters(), 1.0)
        agent.critic_optim.step()

        for tp, p in zip(agent.critic_target.parameters(), agent.critic.parameters()):
            tp.data.copy_(tp.data * (1.0 - agent.tau) + p.data * agent.tau)

        if step == 1 or step % 300 == 0 or step == CRITIC_WARMUP_STEPS:
         q_val = torch.min(q1, q2).mean().item()
         print(f"   Step {step:4d}/{CRITIC_WARMUP_STEPS} | Critic Loss: {qf_loss.item():.5f} | Q_mean: {q_val:6.2f}")

    # 3. 저장
    agent.epsilon = POST_BC_EPSILON
    agent.total_updates = CRITIC_WARMUP_STEPS
    agent.save_models(Config.CHECKPOINT_DIR)
    print(f"\n✅ 사전학습 체크포인트 저장 완료 -> {os.path.join(Config.CHECKPOINT_DIR, 'sac_checkpoint.pt')}")


if __name__ == "__main__":
    main()