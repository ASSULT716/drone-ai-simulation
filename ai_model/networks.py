import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from config import Config

LOG_SIG_MIN = -5.0
LOG_SIG_MAX = -1.2   # std 최대 ~0.30
EPSILON = 1e-6
EXTRA_GOAL_DIM = 6


def augment_goal_features(state: torch.Tensor) -> torch.Tensor:
    """59D 원시 상태 내부에서 목표 정밀 조준용 다중 스케일 특징 6차원 생성 (End-to-End 내부 인코더)"""
    gx = state[:, 12:13]  # goal_x / 1100m
    gy = state[:, 13:14]  # rel_y / 200m
    gz = state[:, 14:15]  # rel_z / 200m

    zoom_x = torch.tanh(gx * 10.0)                       # 0~110m 구간 해상도 10배 확대
    zoom_y = torch.tanh(gy * 8.0)                        # ±25m 구간 해상도 8배 확대
    zoom_z = torch.tanh(gz * 8.0)                        # ±25m 구간 해상도 8배 확대
    fine_y = torch.tanh(gy * 25.0)                       # ±8m 최종 도킹 정밀도 25배 확대
    fine_z = torch.tanh(gz * 25.0)                       # ±8m 최종 도킹 정밀도 25배 확대
    near_w = torch.exp(-torch.clamp(gx, min=0.0) * 6.0)  # 200m 이내 부드러운 근접 지시자

    return torch.cat([state, zoom_x, zoom_y, zoom_z, fine_y, fine_z, near_w], dim=1)


def weights_init_(m: nn.Module):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, a=0.01, nonlinearity="leaky_relu")
        nn.init.constant_(m.bias, 0.0)


class Critic(nn.Module):
    """Twin Q-Network (LayerNorm + 다중 스케일 목표 특징 인코더)"""

    def __init__(
        self,
        state_dim: int = Config.STATE_DIM,
        action_dim: int = Config.ACTION_DIM,
        hidden_dim: int = Config.HIDDEN_DIM,
    ):
        super().__init__()
        in_dim = state_dim + EXTRA_GOAL_DIM + action_dim

        self.q1 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.01),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.01),
            nn.Linear(hidden_dim, 1),
        )

        self.q2 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.01),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.01),
            nn.Linear(hidden_dim, 1),
        )

        self.apply(weights_init_)

    def forward(self, state: torch.Tensor, action: torch.Tensor):
        s_aug = augment_goal_features(state)
        xu = torch.cat([s_aug, action], dim=1)
        return self.q1(xu), self.q2(xu)


class GaussianPolicy(nn.Module):
    """Stochastic Actor (LayerNorm + 다중 스케일 목표 특징 인코더 + 수치 안정 Jacobian)"""

    def __init__(
        self,
        state_dim: int = Config.STATE_DIM,
        action_dim: int = Config.ACTION_DIM,
        hidden_dim: int = Config.HIDDEN_DIM,
    ):
        super().__init__()
        in_dim = state_dim + EXTRA_GOAL_DIM
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.01),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.01),
        )
        self.mean_linear = nn.Linear(hidden_dim, action_dim)
        self.log_std_linear = nn.Linear(hidden_dim, action_dim)

        self.apply(weights_init_)

    def forward(self, state: torch.Tensor):
        s_aug = augment_goal_features(state)
        x = self.backbone(s_aug)
        mean = self.mean_linear(x)
        log_std = self.log_std_linear(x)
        log_std = torch.clamp(log_std, min=LOG_SIG_MIN, max=LOG_SIG_MAX)
        return mean, log_std

    def sample(self, state: torch.Tensor, active_dims: int = None):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        normal = Normal(mean, std)

        x_t = normal.rsample()
        y_t = torch.tanh(x_t)

        log_prob = normal.log_prob(x_t) - 2.0 * (
            0.6931471805599453 - x_t - F.softplus(-2.0 * x_t)
        )

        action = y_t
        mean_action = torch.tanh(mean)

        if active_dims is not None:
            mask = torch.zeros_like(action)
            mask[:, :active_dims] = 1.0
            action = action * mask
            mean_action = mean_action * mask
            log_prob = log_prob[:, :active_dims].sum(dim=1, keepdim=True)
        else:
            log_prob = log_prob.sum(dim=1, keepdim=True)

        return action, log_prob, mean_action


if __name__ == "__main__":
    device = Config.DEVICE
    batch_size = 256

    policy = GaussianPolicy().to(device)
    critic = Critic().to(device)
    dummy_state = torch.randn(batch_size, Config.STATE_DIM, device=device)

    action, log_prob, mean_action = policy.sample(dummy_state, active_dims=3)
    q1, q2 = critic(dummy_state, action.detach())

    assert action.shape == (batch_size, Config.ACTION_DIM)
    assert float(action[:, 3:].abs().max()) == 0.0
    assert torch.isfinite(log_prob).all().item()

    (q1.pow(2) + q2.pow(2)).mean().backward()
    critic.zero_grad()
    q1_pi, q2_pi = critic(dummy_state, action)
    (0.2 * log_prob - torch.min(q1_pi, q2_pi)).mean().backward()

    print(f"✅ networks.py 단독 검증 통과 (Device: {device}, Internal Dim: {Config.STATE_DIM + EXTRA_GOAL_DIM})")