"""Fixed-size GPU replay buffer of simulator transitions, laid out as (time, env)."""

from __future__ import annotations

import torch

from .dimensions import STATE_DIM, XI_DIM

FIELDS = {
    "s": (STATE_DIM, torch.float32),
    "s1": (STATE_DIM, torch.float32),
    "a": (29, torch.float32),
    "a_prev": (29, torch.float32),
    "xi": (XI_DIM, torch.float32),
    "r": ((), torch.float32),
    "f": ((), torch.long),
    "ep_step": ((), torch.int32),
    "done": ((), torch.bool),
    "is_mix": ((), torch.bool),
}


class ReplayBuffer:
    def __init__(self, T: int, N: int, device: str, state_dim: int = STATE_DIM, xi_dim: int = XI_DIM):
        self.T, self.N, self.device = T, N, device
        self.state_dim, self.xi_dim = int(state_dim), int(xi_dim)
        fields = dict(FIELDS)
        fields["s"] = (self.state_dim, torch.float32)
        fields["s1"] = (self.state_dim, torch.float32)
        fields["xi"] = (self.xi_dim, torch.float32)
        self.data = {}
        for k, (shape, dt) in fields.items():
            shp = (T, N) + ((shape,) if isinstance(shape, int) else shape)
            self.data[k] = torch.zeros(shp, dtype=dt, device=device)
        self.ptr, self.size = 0, 0

    def add(self, tr: dict):
        for k in FIELDS:
            if k in tr:
                self.data[k][self.ptr] = tr[k]
            elif k == "is_mix":
                self.data[k][self.ptr].zero_()
            else:
                raise KeyError(k)
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)

    def _row(self, age: torch.Tensor) -> torch.Tensor:
        """Map age-ordered time index (0 = oldest) to the storage row."""
        return (self.ptr - self.size + age) % self.T

    def sample_windows(self, B: int, k: int):
        """k-step windows; returns dict of (B, k, ...) tensors and a validity mask (B, k)."""
        if k < 1 or k > self.size:
            raise ValueError(f"Cannot sample {k}-step windows from {self.size} buffered steps")
        t0 = torch.randint(0, self.size - k + 1, (B,), device=self.device)
        env = torch.randint(0, self.N, (B,), device=self.device)
        ages = t0.unsqueeze(-1) + torch.arange(k, device=self.device)
        rows = self._row(ages)
        e = env.unsqueeze(-1).expand_as(rows)
        out = {key: self.data[key][rows, e] for key in ("s", "s1", "a", "xi", "done")}
        # transition j is valid if no episode ended at transitions 0..j-1
        d = out["done"].float()
        mask = torch.cumprod(torch.cat((torch.ones(B, 1, device=self.device), 1 - d[:, :-1]), -1), -1)
        out["mask"] = mask
        return out

    def sample_starts(self, B: int, hist: int):
        """Start points for imagination plus the indices of their observation history (oldest first)."""
        age = torch.randint(0, self.size, (B,), device=self.device)
        env = torch.randint(0, self.N, (B,), device=self.device)
        row = self._row(age)
        ep_step = self.data["ep_step"][row, env].long()
        back = torch.arange(hist - 1, -1, -1, device=self.device)  # hist-1 ... 0
        back = torch.minimum(back.unsqueeze(0), ep_step.unsqueeze(-1))  # stay inside the episode
        back = torch.minimum(back, age.unsqueeze(-1))  # stay inside the buffer
        hrows = self._row(age.unsqueeze(-1) - back)
        henv = env.unsqueeze(-1).expand_as(hrows)
        start = {k: self.data[k][row, env] for k in ("s", "a_prev", "xi", "f", "is_mix")}
        hist_d = {k: self.data[k][hrows, henv] for k in ("s", "a_prev", "xi", "f")}
        return start, hist_d

    def sample_transitions(self, B: int, prefer_non_terminal: bool = True) -> dict[str, torch.Tensor]:
        """Sample ``B`` single-step real-simulator transitions ``(s, s1, is_mix)`` for AMP training."""
        if self.size < 1:
            raise ValueError("Cannot sample transitions from an empty replay buffer")
        if not prefer_non_terminal:
            age = torch.randint(0, self.size, (B,), device=self.device)
            env = torch.randint(0, self.N, (B,), device=self.device)
            row = self._row(age)
            return {k: self.data[k][row, env] for k in ("s", "s1", "is_mix")}
        s_list, s1_list, mix_list = [], [], []
        got = 0
        for _ in range(8):
            draw = max(2 * (B - got), 64)
            age = torch.randint(0, self.size, (draw,), device=self.device)
            env = torch.randint(0, self.N, (draw,), device=self.device)
            row = self._row(age)
            ok = ~self.data["done"][row, env]
            idx = ok.nonzero(as_tuple=False).squeeze(-1)[: B - got]
            if idx.numel() > 0:
                r_ok, e_ok = row[idx], env[idx]
                s_list.append(self.data["s"][r_ok, e_ok])
                s1_list.append(self.data["s1"][r_ok, e_ok])
                mix_list.append(self.data["is_mix"][r_ok, e_ok])
                got += int(idx.numel())
                if got >= B:
                    break
        if got < B:
            rem = B - got
            age = torch.randint(0, self.size, (rem,), device=self.device)
            env = torch.randint(0, self.N, (rem,), device=self.device)
            row = self._row(age)
            s_list.append(self.data["s"][row, env])
            s1_list.append(self.data["s1"][row, env])
            mix_list.append(self.data["is_mix"][row, env])
        return {"s": torch.cat(s_list), "s1": torch.cat(s1_list), "is_mix": torch.cat(mix_list)}
