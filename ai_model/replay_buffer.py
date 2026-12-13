import numpy as np
import torch
from config import Config

def compute_funnel_potential(dx, dy, dz):
    """보존형 2중 스케일 정렬 포텐셜 (왕복 파밍 원천 차단, 160m 장애물 회피 비간섭)"""
    w_x = np.where(dx >= 0.0, np.exp(-((dx / 120.0) ** 2)), np.exp(-((dx / 20.0) ** 2)))
    err_sq = (dy ** 2) + 1.5 * (dz ** 2)
    wide = 15.0 * np.exp(-err_sq / 900.0)
    narrow = 20.0 * np.exp(-err_sq / 64.0)
    return w_x * (wide + narrow)

class ReplayBuffer:
    def __init__(
        self,
        state_dim: int = Config.STATE_DIM,
        action_dim: int = Config.ACTION_DIM,
        max_size: int = 500_000,
        device: torch.device = Config.DEVICE,
    ):
        self.max_size = max_size
        self.ptr = 0
        self.size = 0
        self.device = device

        self.state = np.zeros((max_size, state_dim), dtype=np.float32)
        self.action = np.zeros((max_size, action_dim), dtype=np.float32)
        self.reward = np.zeros((max_size, 1), dtype=np.float32)
        self.next_state = np.zeros((max_size, state_dim), dtype=np.float32)
        self.mask = np.zeros((max_size, 1), dtype=np.float32)

    def push(self, state, action, reward, next_state, done):
        self.state[self.ptr] = state
        self.action[self.ptr] = action
        self.reward[self.ptr] = reward
        self.next_state[self.ptr] = next_state
        # done == True일 때 미래 Q-Value 차단을 위해 mask = 0.0 저장
        self.mask[self.ptr] = 0.0 if done else 1.0

        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size: int):
        ind = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.state[ind]).to(self.device),
            torch.from_numpy(self.action[ind]).to(self.device),
            torch.from_numpy(self.reward[ind]).to(self.device),
            torch.from_numpy(self.next_state[ind]).to(self.device),
            torch.from_numpy(self.mask[ind]).to(self.device),
        )

    def load_npz(self, npz_path: str):
        """오프라인 시범 데이터(.npz) 사전 적재 (보존형 2중 스케일 퍼널 + 근접/대미지 통일)"""
        data = np.load(npz_path)
        states = np.asarray(data["states"], dtype=np.float32).copy()
        actions = data["actions"].copy()
        actions[:, 3:] = 0.0
        next_states = np.asarray(data["next_states"], dtype=np.float32).copy()
        states[:, [1, 3, 10]] = 0.0
        next_states[:, [1, 3, 10]] = 0.0
        dones = np.asarray(data["dones"], dtype=np.float32)
        raw_rewards = np.asarray(data["rewards"], dtype=np.float32)

        dx0, dy0, dz0 = states[:, 12] * 1100.0, states[:, 13] * 200.0, states[:, 14] * 200.0
        dx1, dy1, dz1 = next_states[:, 12] * 1100.0, next_states[:, 13] * 200.0, next_states[:, 14] * 200.0

        dist0 = np.sqrt(dx0**2 + dy0**2 + dz0**2)
        dist1 = np.sqrt(dx1**2 + dy1**2 + dz1**2)
        prog_3d = np.where(np.abs(dist0 - dist1) > 20.0, 0.0, dist0 - dist1)

        # 보존형 2중 스케일 정렬 포텐셜 차분 (obst 무관 -> 80m 이내 꺼짐 및 왕복 파밍 원천 차단)
        phi0 = compute_funnel_potential(dx0, dy0, dz0)
        phi1 = compute_funnel_potential(dx1, dy1, dz1)
        funnel_bonus = np.clip(phi1 - phi0, -3.0, 3.0)

        # 순항 구간 근접(22.5m 이내) 및 근거리 과속(30m 이내 Fwd > 0.5) 페널티
        obst_max = next_states[:, 35:59].max(axis=1)
        cruise_mask = (dx1 < 1035.0) & (dist1 > 30.0)
        prox_ratio = np.clip((obst_max - 0.85) / 0.15, 0.0, 1.0)
        prox_pen = np.where(cruise_mask, -0.25 * (prox_ratio ** 2), 0.0)

        speed_ratio = np.clip((obst_max - 0.80) / 0.20, 0.0, 1.0)
        overspeed_pen = np.where(
            cruise_mask & (actions[:, 2] > 0.5),
            -0.12 * speed_ratio * (actions[:, 2] - 0.5),
            0.0,
        )

        # UE5 비종료 스침·대미지(-0.5 미만) 즉시 감점 강화
        dmg_pen = np.where((dones < 0.5) & (raw_rewards < -0.5), -3.0, 0.0)

        shaped = raw_rewards + (prog_3d * 0.05) + funnel_bonus + prox_pen + overspeed_pen + dmg_pen - 0.03

        is_success = (dones > 0.5) & (raw_rewards >= 9.5)
        is_crash = (dones > 0.5) & (~is_success)
        rewards = np.where(is_success, 60.0, np.where(is_crash, -25.0, shaped))
        rewards = np.clip(rewards, -60.0, 60.0)

        for s, a, r, ns, d in zip(states, actions, rewards, next_states, dones):
            self.push(s, a, float(r), ns, bool(d))
        print(f"📦 오프라인 데이터 {len(states)}개 적재 완료 (현재 버퍼 크기: {self.size})")

    def __len__(self):
        return self.size


if __name__ == "__main__":
    buf = ReplayBuffer()
    for i in range(300):
        s = np.random.randn(Config.STATE_DIM).astype(np.float32)
        a = np.random.uniform(-1.0, 1.0, size=(Config.ACTION_DIM,)).astype(np.float32)
        r = float(np.random.randn())
        ns = np.random.randn(Config.STATE_DIM).astype(np.float32)
        d = (i % 50 == 49)
        buf.push(s, a, r, ns, d)

    s_b, a_b, r_b, ns_b, m_b = buf.sample(256)
    print(f"✅ Buffer len: {len(buf)}")
    print(f"   state : {tuple(s_b.shape)}, device={s_b.device}")
    print(f"   action: {tuple(a_b.shape)}, device={a_b.device}")
    print(f"   reward: {tuple(r_b.shape)}, device={r_b.device}")
    print(f"   next_s: {tuple(ns_b.shape)}, device={ns_b.device}")
    print(f"   mask  : {tuple(m_b.shape)}, device={m_b.device}, unique={torch.unique(m_b).tolist()}")