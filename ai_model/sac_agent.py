import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam

from config import Config
from networks import Critic, GaussianPolicy


class SACAgent:
    def __init__(
        self,
        state_dim: int = Config.STATE_DIM,
        action_dim: int = Config.ACTION_DIM,
        hidden_dim: int = Config.HIDDEN_DIM,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = Config.DEVICE

        self.gamma = getattr(Config, "GAMMA", 0.99)
        self.tau = getattr(Config, "TAU", 0.005)
        self.auto_entropy_tuning = getattr(Config, "AUTO_ENTROPY_TUNING", True)

        # Epsilon-greedy 탐색 파라미터
        self.epsilon = getattr(Config, "EPSILON_START", 0.30)
        self.epsilon_min = getattr(Config, "EPSILON_END", 0.02)
        self.epsilon_decay = getattr(Config, "EPSILON_DECAY", 0.995)
        self.total_updates = 0

        # Critic & Target Critic
        self.critic = Critic(state_dim, action_dim, hidden_dim).to(self.device)
        self.critic_target = Critic(state_dim, action_dim, hidden_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=Config.LR_CRITIC)

        # Policy (Actor)
        self.policy = GaussianPolicy(state_dim, action_dim, hidden_dim).to(self.device)
        self.policy_optim = Adam(self.policy.parameters(), lr=getattr(Config, "LR_ACTOR", 3e-4))

        # Automatic Entropy Tuning (Alpha)
        init_alpha = getattr(Config, "INIT_ALPHA", 0.2)
        self.active_action_dim = 3
        self.target_entropy = -1.8  # 기존 -3.0 -> -1.8 (std가 상한에 계속 고정되는 현상 완화)
        self.log_alpha = torch.tensor(
            np.log(init_alpha), dtype=torch.float32, device=self.device, requires_grad=True
        )
        self.alpha_optim = Adam([self.log_alpha], lr=getattr(Config, "LR_ALPHA", 3e-4))
        self.min_log_alpha = float(np.log(0.01))

        self.active_action_dim = 3
        self.target_entropy = -float(self.active_action_dim)  # -8.0 -> -3.0 (실제 제어 3축)
        self.min_log_alpha = float(np.log(0.01))
        self.max_log_alpha = float(np.log(0.15))              # Alpha 상한 고정
        self.last_debug = {"q_mean": 0.0, "log_pi": 0.0, "std_mean": 0.0}

    def select_action(self, state: np.ndarray, evaluate: bool = False) -> np.ndarray:
        if not evaluate and np.random.rand() < self.epsilon:
            return np.random.uniform(-1.0, 1.0, size=(self.action_dim,)).astype(np.float32)

        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            if evaluate:
                _, _, action = self.policy.sample(state_t)
            else:
                action, _, _ = self.policy.sample(state_t)
        return action.squeeze(0).cpu().numpy().astype(np.float32)

    def update_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def _sample_tensors(self, buf, n: int):
        s, a, r, ns, d = buf.sample(n)
        to_t = lambda x: x.to(self.device) if isinstance(x, torch.Tensor) else torch.as_tensor(x, dtype=torch.float32, device=self.device)
        return (
            to_t(s),
            to_t(a),
            to_t(r).reshape(-1, 1),
            to_t(ns),
            to_t(d).reshape(-1, 1),
        )

    def update_parameters(
         self,
         memory,
         batch_size: int = Config.BATCH_SIZE,
         update_actor: bool = True,
         demo_memory=None,
         success_memory=None,
         sac_weight: float = 0.15,
         bc_weight: float = 2.0,
     ):
        use_demo = (demo_memory is not None) and (len(demo_memory) >= batch_size // 4)
        use_succ = (success_memory is not None) and (len(success_memory) >= batch_size // 4)

        # 1. 배치 혼합: 온라인(50%) + 오프라인 시범(25%) + 온라인 성공 버퍼(25%)
        n_succ = (batch_size // 4) if use_succ else 0
        n_demo = (batch_size // 4) if use_demo else 0
        n_online = batch_size - n_succ - n_demo

        parts = [self._sample_tensors(memory, n_online)]
        d_s = d_a = None
        if use_demo:
            demo_part = self._sample_tensors(demo_memory, n_demo)
            parts.append(demo_part)
            d_s, d_a = demo_part[0], demo_part[1]
        if use_succ:
            succ_part = self._sample_tensors(success_memory, n_succ)
            parts.append(succ_part)
            # 온라인 연속-액션 성공 궤적을 Q-Filtered 앵커(Self-Imitation)에 병합
            if d_s is not None:
                d_s = torch.cat([d_s, succ_part[0]], dim=0)
                d_a = torch.cat([d_a, succ_part[1]], dim=0)
            else:
                d_s, d_a = succ_part[0], succ_part[1]

        state_batch = torch.cat([p[0] for p in parts], dim=0)
        action_batch = torch.cat([p[1] for p in parts], dim=0)
        reward_batch = torch.cat([p[2] for p in parts], dim=0)
        next_state_batch = torch.cat([p[3] for p in parts], dim=0)
        mask_batch = torch.cat([p[4] for p in parts], dim=0)  # ReplayBuffer.sample()이 이미 mask(진행=1, 종료=0) 반환

        # 2. Critic 업데이트 (3축 마스킹 + Q 타깃 안전 클램프)
        with torch.no_grad():
            next_state_action, next_state_log_pi, _ = self.policy.sample(
                next_state_batch, active_dims=self.active_action_dim
            )
            qf1_next_target, qf2_next_target = self.critic_target(next_state_batch, next_state_action)
            alpha = self.log_alpha.exp().detach()
            min_qf_next_target = torch.min(qf1_next_target, qf2_next_target) - alpha * next_state_log_pi
            next_q_value = torch.clamp(
                reward_batch + mask_batch * self.gamma * min_qf_next_target,
                min=-50.0,
                max=150.0,
            )

        qf1, qf2 = self.critic(state_batch, action_batch)
        qf_loss = F.smooth_l1_loss(qf1, next_q_value) + F.smooth_l1_loss(qf2, next_q_value)

         # OOD 액션 과대평가 방지 (Lightweight CQL): 성공/시범 상태에서 무작위 액션 Q가 정상 액션 Q를 넘지 못하게 억제
        if d_s is not None:
         rand_a = torch.zeros_like(d_a)
         rand_a[:, : self.active_action_dim] = torch.empty(
             (d_a.shape[0], self.active_action_dim), device=self.device
         ).uniform_(-1.0, 1.0)
         q1_d, q2_d = self.critic(d_s, d_a)
         q1_r, q2_r = self.critic(d_s, rand_a)
         ood_pen = (
             F.relu(q1_r - q1_d.detach()).pow(2).mean()
             + F.relu(q2_r - q2_d.detach()).pow(2).mean()
         )
         qf_loss = qf_loss + 0.05 * ood_pen

        self.critic_optim.zero_grad()
        qf_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optim.step()

        self.last_debug["q_mean"] = float(torch.min(qf1, qf2).mean().item())
        policy_loss_val = 0.0
        alpha_loss_val = 0.0

        # 3. Policy & Alpha 업데이트 (3축 집중 + TD3+BC + Self-Imitation)
        if update_actor:
            pi, log_pi, _ = self.policy.sample(state_batch, active_dims=self.active_action_dim)
            qf1_pi, qf2_pi = self.critic(state_batch, pi)
            min_qf_pi = torch.min(qf1_pi, qf2_pi)
            alpha = self.log_alpha.exp().detach()

            q_scale = torch.clamp(min_qf_pi.abs().mean().detach(), min=5.0)
            lmbda = sac_weight / q_scale
            sac_policy_loss = lmbda * (alpha * log_pi - min_qf_pi).mean()

            bc_loss = torch.tensor(0.0, device=self.device)
            if (d_s is not None) and bc_weight > 0.0:
                mean_demo, log_std_demo = self.policy(d_s)
                pred_demo = torch.tanh(mean_demo)
                active_mask = torch.zeros_like(pred_demo)
                active_mask[:, : self.active_action_dim] = 1.0
                with torch.no_grad():
                    q_demo = torch.min(*self.critic(d_s, d_a))
                    q_pi_demo = torch.min(*self.critic(d_s, pred_demo * active_mask))
                    q_filter = (q_demo > q_pi_demo).float()
                # Critic이 더 나은 액션을 찾으면 BC 고정을 낮춰(0.2) SAC 개선 허용
                q_weight = 0.5 + 0.5 * q_filter  # 기존 0.2 + 0.8 * q_filter -> 이륙·전진 망각 차단
                mse_3d = (pred_demo[:, :3] - d_a[:, :3]).pow(2).mean(dim=1, keepdim=True)
                zero_unused = pred_demo[:, 3:].pow(2).mean(dim=1, keepdim=True)
                bc_loss = (q_weight * mse_3d + 0.5 * zero_unused).mean()
                self.last_debug["std_mean"] = float(log_std_demo[:, :3].exp().mean().item())

            policy_loss = sac_policy_loss + bc_weight * bc_loss

            self.policy_optim.zero_grad()
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
            self.policy_optim.step()
            policy_loss_val = policy_loss.item()
            self.last_debug["log_pi"] = float(log_pi.mean().item())

            if self.auto_entropy_tuning:
                alpha_loss = -(self.log_alpha * (log_pi + self.target_entropy).detach()).mean()
                self.alpha_optim.zero_grad()
                alpha_loss.backward()
                self.alpha_optim.step()
                with torch.no_grad():
                    self.log_alpha.clamp_(min=self.min_log_alpha, max=self.max_log_alpha)
                alpha_loss_val = alpha_loss.item()

        # 4. Target Critic Soft Update
        self.total_updates += 1
        for target_param, param in zip(self.critic_target.parameters(), self.critic.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - self.tau) + param.data * self.tau)

        return qf_loss.item(), policy_loss_val, alpha_loss_val, float(self.log_alpha.exp().item())

    def _resolve_ckpt_path(self, path: str) -> str:
        if path.endswith(".pt") or path.endswith(".pth"):
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            return path
        os.makedirs(path, exist_ok=True)
        return os.path.join(path, "sac_checkpoint.pt")

    def save_models(self, path: str = Config.CHECKPOINT_DIR):
        ckpt_path = self._resolve_ckpt_path(path)
        torch.save(
            {
                "policy": self.policy.state_dict(),
                "critic": self.critic.state_dict(),
                "critic_target": self.critic_target.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(),
                "policy_optim": self.policy_optim.state_dict(),
                "critic_optim": self.critic_optim.state_dict(),
                "alpha_optim": self.alpha_optim.state_dict(),
                "epsilon": self.epsilon,
                "total_updates": self.total_updates,
            },
            ckpt_path,
        )

    def load_models(self, path: str = Config.CHECKPOINT_DIR):
        ckpt_path = self._resolve_ckpt_path(path)
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self.policy.load_state_dict(ckpt["policy"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        with torch.no_grad():
            self.log_alpha.copy_(ckpt["log_alpha"].to(self.device))
        self.policy_optim.load_state_dict(ckpt["policy_optim"])
        self.critic_optim.load_state_dict(ckpt["critic_optim"])
        self.alpha_optim.load_state_dict(ckpt["alpha_optim"])
        self.epsilon = float(ckpt.get("epsilon", self.epsilon))
        self.total_updates = int(ckpt.get("total_updates", 0))


if __name__ == "__main__":
    import tempfile
    from replay_buffer import ReplayBuffer

    buf = ReplayBuffer()
    for i in range(500):
        s = np.random.randn(Config.STATE_DIM).astype(np.float32)
        a = np.random.uniform(-1.0, 1.0, size=(Config.ACTION_DIM,)).astype(np.float32)
        r = float(np.random.randn())
        ns = np.random.randn(Config.STATE_DIM).astype(np.float32)
        d = (i % 100 == 99)
        buf.push(s, a, r, ns, d)

    agent = SACAgent()
    for step in range(50):
        qf_l, pi_l, a_l, alpha_v = agent.update_parameters(buf, 256)
        assert np.isfinite([qf_l, pi_l, a_l, alpha_v]).all(), "Non-finite loss detected!"

    test_state = np.random.randn(Config.STATE_DIM).astype(np.float32)
    out_before = agent.select_action(test_state, evaluate=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        agent.save_models(tmpdir)
        agent_reloaded = SACAgent()
        agent_reloaded.load_models(tmpdir)
        out_after = agent_reloaded.select_action(test_state, evaluate=True)

    assert np.allclose(out_before, out_after, atol=1e-6), "Reloaded output mismatch!"
    print("✅ sac_agent.py 단독 검증 통과")
    print(f"   50회 업데이트 최종값 -> Q_Loss: {qf_l:.4f} | Pi_Loss: {pi_l:.4f} | Alpha_Loss: {a_l:.4f} | Alpha: {alpha_v:.4f}")
    print(f"   체크포인트 복원 오차  -> max_diff: {np.max(np.abs(out_before - out_after)):.2e}")