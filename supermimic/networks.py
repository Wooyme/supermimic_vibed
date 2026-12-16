"""World model, policy (motion encoder + shared decoder), and critic (paper Table A.4)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dimensions import inv_dim_for
from .mdp import INV_DIM, NUM_J, XI_DIM, invariant_features
from .motion import CONTROL_DT
from .rotations import so3_exp


def mlp(inp: int, hidden: list[int], out: int) -> nn.Sequential:
    """``inp -> (Linear -> LayerNorm -> GELU)* -> Linear(out)``, as the official code uses for every net."""
    layers, d = [], inp
    for h in hidden:
        layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.GELU()]
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    """Running mean/std normalizer; updated from data without gradients, frozen after ``max_count``."""

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count, self.eps = max_count, eps

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        x = x.reshape(-1, x.shape[-1]).float()
        if self.count >= self.max_count:
            return
        n = x.shape[0]
        m, v = x.mean(0), x.var(0, unbiased=False)
        tot = self.count + n
        delta = m - self.mean
        self.mean += delta * n / tot
        self.var = (self.var * self.count + v * n + delta**2 * self.count * n / tot) / tot
        self.count = tot

    def forward(self, x):
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self):
        return torch.sqrt(self.var + self.eps**2)


WM_OUT = 3 + 3 + NUM_J  # [dv_b, dw_b, dqd]: acceleration-level increments only

# bf16 autocast for MLP matmuls only (state integration, FK, rewards stay fp32)
AMP_DTYPE: torch.dtype | None = None


def run_mlp(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if AMP_DTYPE is None:
        return net(x)
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        return net(x).float()


# World-model loss: Bryson's rule, each channel group weighted by 1 / nominal_error^2 (official values).
# Root velocities are supervised too: the tracking reward depends on body velocities.
NOMINAL_ERROR = {"root_pos": 0.01, "root_ori": 0.02, "root_lin_vel": 0.1, "root_ang_vel": 0.3, "joint_pos": 0.1, "joint_vel": 3.14}


class WorldModel(nn.Module):
    """Deterministic dynamics s_{t+1} = f(s_t, a_t, xi).

    The network predicts only acceleration-level increments in the current root frame
    (root linear/angular velocity and joint velocity); positions and the root rotation are
    integrated analytically and semi-implicitly, so every prediction is kinematically
    consistent. Pose updates weight the increment by ``(d + 1) / (2 d)`` for ``d`` physics
    substeps of constant acceleration, as in the official implementation.
    """

    def __init__(
        self,
        hidden=(2048, 2048, 2048),
        dt: float = CONTROL_DT,
        substeps: int = 4,
        heading_mode: str = "pelvis_x",
        num_passive: int = 0,
        xi_dim: int = XI_DIM,
    ):
        super().__init__()
        if heading_mode not in ("pelvis_x", "pelvis_y"):
            raise ValueError(f"Unsupported heading_mode: {heading_mode!r}")
        self.heading_mode = heading_mode
        self.num_passive = int(num_passive)
        self.num_joints = NUM_J + self.num_passive
        self.xi_dim = int(xi_dim)
        self.out_dim = 3 + 3 + self.num_joints
        self.in_dim = inv_dim_for(self.num_passive) + NUM_J + self.xi_dim
        self.net = mlp(self.in_dim, list(hidden), self.out_dim)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(self.out_dim, eps=1e-4)
        self.dt = dt
        self.c = (substeps + 1) / (2 * substeps)

    def inputs(self, S, a, xi_n):
        return torch.cat((invariant_features(S, heading_mode=self.heading_mode), a, xi_n), -1)

    @staticmethod
    def targets(S, S1):
        """Acceleration-level increments from S to S1 in the root frame of S (the network output space)."""
        p, R, v, w, q, qd = S
        p1, R1, v1, w1, q1, qd1 = S1
        Rt = R.transpose(-1, -2)
        return torch.cat(((Rt @ (v1 - v).unsqueeze(-1)).squeeze(-1), (Rt @ (w1 - w).unsqueeze(-1)).squeeze(-1), qd1 - qd), -1)

    def step(self, S, a, xi_n):
        p, R, v, w, q, qd = S
        y = run_mlp(self.net, self.in_norm(self.inputs(S, a, xi_n)))
        d = y * self.out_norm.std() + self.out_norm.mean
        dv_b, dw_b, dqd = d.split((3, 3, self.num_joints), -1)
        dv = (R @ dv_b.unsqueeze(-1)).squeeze(-1)
        dw = (R @ dw_b.unsqueeze(-1)).squeeze(-1)
        c, dt = self.c, self.dt
        p1 = p + (v + c * dv) * dt
        R1 = so3_exp((w + c * dw) * dt) @ R  # world-frame angular velocity
        return (p1, R1, v + dv, w + dw, q + (qd + c * dqd) * dt, qd + dqd)

    @staticmethod
    def weighted_sq_error(S_hat, S):
        """Per-channel squared errors weighted by Bryson's rule (1 / nominal^2): root position, root rotation
        (``sqrt(1/2) * R`` so the squared difference is ~theta^2), root velocities, joint positions and velocities."""
        ph, Rh = S_hat[0], S_hat[1]
        p, R = S[0], S[1]
        e = (
            ((ph - p) / NOMINAL_ERROR["root_pos"]) ** 2,
            (((Rh - R).flatten(-2) * 0.5**0.5) / NOMINAL_ERROR["root_ori"]) ** 2,
            ((S_hat[2] - S[2]) / NOMINAL_ERROR["root_lin_vel"]) ** 2,
            ((S_hat[3] - S[3]) / NOMINAL_ERROR["root_ang_vel"]) ** 2,
            ((S_hat[4] - S[4]) / NOMINAL_ERROR["joint_pos"]) ** 2,
            ((S_hat[5] - S[5]) / NOMINAL_ERROR["joint_vel"]) ** 2,
        )
        return torch.cat(e, -1)


def perturb_sphere_geodesic(
    u: torch.Tensor,
    target_cos_dist: torch.Tensor | float,
    mode: str = "uniform",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Perturb unit vector(s) ``u`` on S^{D-1} along a random geodesic tangent direction.

    Args:
        u: (..., D) vectors (normalized internally to unit length).
        target_cos_dist: scalar float or tensor broadcastable to ``u.shape[:-1]``.
            In ``mode="uniform"``, samples cosine distance ``d ~ Uniform(0, target_cos_dist)``.
            In ``mode="exact"``, applies exact cosine distance ``d = target_cos_dist``.
        mode: ``"uniform"`` or ``"exact"``.
        generator: optional torch.Generator for deterministic sampling.

    Returns:
        Unit vectors ``u_tilde`` of shape ``(..., D)`` satisfying ``1 - <u_hat, u_tilde> = d``.
        Differentiable with respect to ``u``.
    """
    if mode not in ("uniform", "exact"):
        raise ValueError(f"Unsupported perturbation mode: {mode!r}")
    u_hat = F.normalize(u, dim=-1, eps=1e-6)
    if isinstance(target_cos_dist, torch.Tensor):
        d_max = target_cos_dist.to(device=u_hat.device, dtype=u_hat.dtype)
    else:
        d_max = torch.tensor(float(target_cos_dist), device=u_hat.device, dtype=u_hat.dtype)
    while d_max.ndim < u_hat.ndim:
        d_max = d_max.unsqueeze(-1)
    if mode == "uniform":
        rand_shape = u_hat.shape[:-1] + (1,)
        if generator is None:
            r = torch.rand(rand_shape, device=u_hat.device, dtype=u_hat.dtype)
        else:
            r = torch.rand(rand_shape, device=u_hat.device, dtype=u_hat.dtype, generator=generator)
        d = r * d_max
    else:
        d = d_max.expand(u_hat.shape[:-1] + (1,))
    d = d.clamp(0.0, 2.0)
    if generator is None:
        eps = torch.randn_like(u_hat)
    else:
        eps = torch.randn(u_hat.shape, device=u_hat.device, dtype=u_hat.dtype, generator=generator)
    v_raw = eps - (eps * u_hat).sum(-1, keepdim=True) * u_hat
    v = F.normalize(v_raw, dim=-1, eps=1e-6)
    cos_t = 1.0 - d
    sin_t = torch.where((d > 0.0) & (d < 2.0), torch.sqrt((d * (2.0 - d)).clamp(min=1e-12)), torch.zeros_like(d))
    return F.normalize(cos_t * u_hat + sin_t * v, dim=-1, eps=1e-6)


def spherical_uniformity_loss(u: torch.Tensor, t: float = 2.0, max_samples: int = 512) -> torch.Tensor:
    """Wang & Isola (2020) spherical uniformity loss: ``log mean_{i!=j} exp(-t * ||u_i - u_j||^2)``."""
    u = u.reshape(-1, u.shape[-1])
    n = u.shape[0]
    if n < 2:
        return u.sum() * 0.0
    if n > max_samples:
        idx = torch.randperm(n, device=u.device)[:max_samples]
        u = u[idx]
        n = max_samples
    u_hat = F.normalize(u.float(), dim=-1, eps=1e-6)
    sim = u_hat @ u_hat.T
    iu, ju = torch.triu_indices(n, n, offset=1, device=u.device)
    sq_dist = 2.0 - 2.0 * sim[iu, ju]
    return torch.logsumexp(-float(t) * sq_dist, dim=0) - math.log(iu.numel())


def parse_z_hold_choices(spec: str) -> tuple[int, ...]:
    """Parse comma-separated positive hold durations, e.g. ``'1,4'`` -> ``(1, 4)``."""
    choices = tuple(int(tok.strip()) for tok in spec.split(",") if tok.strip())
    if not choices or any(k < 1 for k in choices):
        raise ValueError(f"Invalid --z_hold_choices: {spec!r}; expected comma-separated positive ints")
    return choices


def sample_zoh_refresh_mask(
    batch_size: int,
    horizon: int,
    choices: tuple[int, ...],
    device: torch.device | str,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample a ``(horizon, batch_size)`` bool refresh mask for desynchronized zero-order hold.

    Each batch item draws ``K_b`` uniformly from ``choices`` and a random phase offset
    ``phase_b in [0, K_b)``. Refreshes whenever ``(t + phase_b) % K_b == 0`` and always at ``t == 0``.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    choices_t = torch.tensor(choices, dtype=torch.long, device=device)
    if generator is None:
        idx = torch.randint(0, len(choices), (batch_size,), device=device)
        u = torch.rand(batch_size, device=device)
    else:
        idx = torch.randint(0, len(choices), (batch_size,), device=device, generator=generator)
        u = torch.rand(batch_size, device=device, generator=generator)
    k = choices_t[idx]
    phase = torch.minimum((u * k.float()).floor().long(), k - 1)
    t = torch.arange(horizon, device=device).unsqueeze(1)
    mask = ((t + phase.unsqueeze(0)) % k.unsqueeze(0)) == 0
    mask[0] = True
    return mask


def z_noise_cos_at(it: int, z_noise_cos: float, wm_only_iters: int, warmup_iters: int) -> float:
    """Linear warmup schedule for spherical geodesic cosine-distance noise after ``wm_only_iters``."""
    if z_noise_cos <= 0.0 or it < wm_only_iters:
        return 0.0
    if warmup_iters <= 0:
        return float(z_noise_cos)
    progress = min(1.0, max(0.0, (it - wm_only_iters) / float(warmup_iters)))
    return float(z_noise_cos) * progress


class Policy(nn.Module):
    """a = dec(enc(g), o_{t-9:t}); deterministic, latent z in [-1, 1]^D (tanh) or S^{D-1} (sphere)."""

    def __init__(
        self,
        obs_dim: int,
        goal_dim: int,
        hist: int = 10,
        z_dim: int = 32,
        latent_mode: str = "tanh",
    ):
        super().__init__()
        if latent_mode not in ("tanh", "sphere"):
            raise ValueError(f"Unsupported latent_mode: {latent_mode!r}")
        self.hist = hist
        self.z_dim = z_dim
        self.latent_mode = latent_mode
        self._z_scale = math.sqrt(z_dim)
        self.enc = mlp(goal_dim, [2048, 1024, 512, 256], z_dim)
        self.dec = mlp(z_dim + obs_dim * hist, [2048, 1024, 512, 256], NUM_J)
        with torch.no_grad():
            self.dec[-1].weight.mul_(0.01)
            self.dec[-1].bias.zero_()
        self.obs_norm = RunningNorm(obs_dim)
        self.goal_norm = RunningNorm(goal_dim)

    def encode(self, goal: torch.Tensor) -> torch.Tensor:
        """Encode goal into latent z: tanh in [-1, 1]^D for ``'tanh'``, unit vector on S^{D-1} for ``'sphere'``."""
        raw = run_mlp(self.enc, self.goal_norm(goal))
        if self.latent_mode == "sphere":
            return F.normalize(raw, dim=-1, eps=1e-6)
        return torch.tanh(raw)

    def decode(self, obs_hist: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Decode action from ``obs_hist`` ``(..., hist, obs_dim)`` and latent ``z`` ``(..., z_dim)``.

        In ``'sphere'`` mode, ``z`` is normalized and scaled by ``sqrt(z_dim)`` internally so
        callers always work in unit-sphere coordinates while the decoder sees O(1)-variance features.
        """
        z_in = F.normalize(z, dim=-1, eps=1e-6) * self._z_scale if self.latent_mode == "sphere" else z
        o = self.obs_norm(obs_hist).flatten(-2)
        return run_mlp(self.dec, torch.cat((z_in, o), -1))

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """obs_hist: (B, hist, obs_dim) noisy observations, newest last."""
        return self.decode(obs_hist, self.encode(goal))


class Critic(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = mlp(in_dim, [256, 128], 1)
        self.norm = RunningNorm(in_dim)

    def forward(self, x):
        return run_mlp(self.net, self.norm(x)).squeeze(-1)
