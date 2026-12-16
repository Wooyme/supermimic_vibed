"""Capsule head-shell mass/inertia math and domain randomization matching BFM-Zero g1_29dof_head_flex."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

HEAD_SHELL_DR_DIM = 10

# Canonical order of the 10-D head-shell DR vector appended to sim context xi[33:43]:
# [mass, height, radius, thickness, com_x, com_y, k_scale_pitch, k_scale_roll, c_scale_pitch, c_scale_roll]
HEAD_SHELL_DR_KEYS: tuple[str, ...] = (
    "mass",
    "height",
    "radius",
    "thickness",
    "com_x",
    "com_y",
    "stiffness_scale_pitch",
    "stiffness_scale_roll",
    "damping_scale_pitch",
    "damping_scale_roll",
)

# Default BFM-Zero ranges from humanoidverse/config/domain_rand/domain_rand.yaml
DEFAULT_HEAD_SHELL_RANGE: dict[str, list[float]] = {
    "mass": [1.2, 2.8],
    "height": [0.3, 0.4],
    "radius": [0.10, 0.15],
    "thickness": [0.003, 0.01],
    "com_x": [-0.02, 0.02],
    "com_y": [-0.02, 0.02],
    "stiffness_scale": [0.8, 1.25],
    "damping_scale": [0.8, 1.25],
}

# Nominal BFM-Zero g1_29dof_head_flex shell parameters (head_shell.json + unit gain scales).
HEAD_SHELL_NOMINAL_XI: tuple[float, ...] = (
    1.8,
    0.30,
    0.11,
    0.005,
    0.0,
    0.0,
    1.0,
    1.0,
    1.0,
    1.0,
)

# Linear normalization midpoints and half-widths mapping DEFAULT_HEAD_SHELL_RANGE -> [-1, 1].
_HEAD_XI_MID: tuple[float, ...] = (
    2.0,
    0.35,
    0.125,
    0.0065,
    0.0,
    0.0,
    1.025,
    1.025,
    1.025,
    1.025,
)
_HEAD_XI_HALF: tuple[float, ...] = (
    0.8,
    0.05,
    0.025,
    0.0035,
    0.02,
    0.02,
    0.225,
    0.225,
    0.225,
    0.225,
)


@dataclass(frozen=True)
class CapsuleShell:
    """Mass properties of a uniform, closed capsule wall, in SI units (exact port of BFM-Zero)."""

    height: float = 0.30
    radius: float = 0.11
    thickness: float = 0.005
    mass: float = 1.8

    def __post_init__(self):
        values = (self.height, self.radius, self.thickness, self.mass)
        if not all(np.isfinite(v) and v > 0 for v in values):
            raise ValueError("Capsule dimensions and mass must be finite and positive")
        if self.height < 2 * self.radius or self.thickness >= self.radius:
            raise ValueError("Need height >= diameter and thickness < radius")

    @property
    def half_length(self) -> float:
        """Half of the straight segment; excludes both hemispherical caps."""
        return self.height / 2 - self.radius

    def _solid_properties(self, radius: float):
        a, r = self.half_length, radius
        volume = np.pi * (2 * a * r**2 + 4 * r**3 / 3)
        axial = np.pi * (a * r**4 + 8 * r**5 / 15)
        transverse = np.pi * (
            a * r**4 / 2
            + 2 * r**2 * a**3 / 3
            + 8 * r**5 / 15
            + a * r**4
            + 4 * a**2 * r**3 / 3
        )
        return volume, np.diag([transverse, transverse, axial])

    @property
    def inertia(self) -> np.ndarray:
        """3x3 inertia tensor about the shell COM, with the capsule axis along local Z."""
        vo, io = self._solid_properties(self.radius)
        vi, ii = self._solid_properties(self.radius - self.thickness)
        return (io - ii) * (self.mass / (vo - vi))


def validate_shell_ranges(ranges: dict) -> None:
    """Reject ranges that could produce an invalid shell or joint gain."""
    for key in ("height", "radius", "thickness", "mass", "com_x", "com_y", "stiffness_scale", "damping_scale"):
        if len(ranges[key]) != 2 or ranges[key][0] > ranges[key][1]:
            raise ValueError(f"Head shell range {key} must be [low, high], got {ranges[key]}")
    for key in ("height", "radius", "thickness", "mass", "stiffness_scale", "damping_scale"):
        if ranges[key][0] <= 0:
            raise ValueError(f"Head shell range {key} must be positive, got {ranges[key]}")
    if ranges["thickness"][1] >= ranges["radius"][0]:
        raise ValueError("Largest shell thickness must be below the smallest radius")
    CapsuleShell(
        height=ranges["height"][0],
        radius=ranges["radius"][1],
        thickness=ranges["thickness"][1],
        mass=ranges["mass"][0],
    )


def sample_shell_properties(
    ranges: dict,
    nominal_height: float,
    nominal_com,
    uniform: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mass properties of independently sampled shells (exact port of BFM-Zero).

    ``uniform`` is ``(n, 6)`` in ``[0, 1)`` for height, radius, thickness, mass, com_x, com_y.
    Returns ``(masses (n,), coms (n, 3), principal_moments (n, 3))``.
    """
    validate_shell_ranges(ranges)
    uniform = np.asarray(uniform, dtype=float)
    values = {
        key: ranges[key][0] + uniform[:, col] * (ranges[key][1] - ranges[key][0])
        for col, key in enumerate(("height", "radius", "thickness", "mass", "com_x", "com_y"))
    }
    coms = np.tile(np.asarray(nominal_com, dtype=float), (len(uniform), 1))
    coms[:, 0] += values["com_x"]
    coms[:, 1] += values["com_y"]
    coms[:, 2] += (values["height"] - nominal_height) / 2.0
    moments = np.array(
        [
            np.diag(CapsuleShell(height=h, radius=r, thickness=t, mass=m).inertia)
            for h, r, t, m in zip(values["height"], values["radius"], values["thickness"], values["mass"])
        ]
    ).reshape(-1, 3)
    return values["mass"], coms, moments


def sample_head_shell_dr(
    n: int,
    ranges: dict,
    nominal_height: float,
    nominal_com,
    device: str | torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample per-env head-shell inertia and passive joint gain scales on ``device``.

    Returns:
        masses: ``(n, 1)`` float32
        coms: ``(n, 1, 3)`` float32
        inertias_9: ``(n, 1, 9)`` float32 (row-major 3x3 diagonal inertia tensor)
        k_scale: ``(n, 2)`` float32 (pitch, roll)
        c_scale: ``(n, 2)`` float32 (pitch, roll)
        xi_head: ``(n, 10)`` float32 in ``HEAD_SHELL_DR_KEYS`` order
    """
    validate_shell_ranges(ranges)
    u6 = torch.rand(n, 6, dtype=torch.float64).numpy()
    masses_np, coms_np, moments_np = sample_shell_properties(ranges, nominal_height, nominal_com, u6)

    # Reconstruct sampled scalar values in exact HEAD_SHELL_DR_KEYS order.
    keys6 = ("height", "radius", "thickness", "mass", "com_x", "com_y")
    vals6 = {
        k: ranges[k][0] + u6[:, col] * (ranges[k][1] - ranges[k][0])
        for col, k in enumerate(keys6)
    }

    k_lo, k_hi = ranges["stiffness_scale"]
    c_lo, c_hi = ranges["damping_scale"]
    k_scale = k_lo + torch.rand(n, 2, device=device, dtype=torch.float32) * (k_hi - k_lo)
    c_scale = c_lo + torch.rand(n, 2, device=device, dtype=torch.float32) * (c_hi - c_lo)

    masses = torch.as_tensor(masses_np, dtype=torch.float32, device=device).unsqueeze(-1)
    coms = torch.as_tensor(coms_np, dtype=torch.float32, device=device).unsqueeze(1)
    inertias_9 = torch.zeros(n, 1, 9, dtype=torch.float32, device=device)
    moments_t = torch.as_tensor(moments_np, dtype=torch.float32, device=device)
    inertias_9[:, 0, 0] = moments_t[:, 0]
    inertias_9[:, 0, 4] = moments_t[:, 1]
    inertias_9[:, 0, 8] = moments_t[:, 2]

    xi_geom = torch.as_tensor(
        np.column_stack([vals6["mass"], vals6["height"], vals6["radius"], vals6["thickness"], vals6["com_x"], vals6["com_y"]]),
        dtype=torch.float32,
        device=device,
    )
    xi_head = torch.cat((xi_geom, k_scale, c_scale), dim=-1)
    return masses, coms, inertias_9, k_scale, c_scale, xi_head


def nominal_head_shell_xi(device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.tensor(HEAD_SHELL_NOMINAL_XI, dtype=dtype, device=device)


def normalize_head_shell_xi(xi_head: torch.Tensor) -> torch.Tensor:
    """Linearly map the 10-D head-shell DR vector into approximately [-1, 1]."""
    mid = xi_head.new_tensor(_HEAD_XI_MID)
    half = xi_head.new_tensor(_HEAD_XI_HALF)
    return (xi_head - mid) / half
