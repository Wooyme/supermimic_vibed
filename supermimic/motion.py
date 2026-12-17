"""Reference motion library: LAFAN1 G1 retargets resampled to 50 Hz, with FK of tracked bodies."""

from __future__ import annotations

import glob
import os

import numpy as np
import torch

from .kinematics import G1Kinematics
from .rotations import mat_to_6d, quat_slerp, quat_to_mat, so3_log, yaw_mat

CONTROL_DT = 0.02
BIN_FRAMES = 50  # 1 s bins for return-based reset sampling
# Goal window: GOAL_FRAMES reference frames GOAL_STRIDE control steps apart (~0.9 s lookahead).
GOAL_FRAMES = 10
GOAL_STRIDE = 5
ACTOR_GOAL_DIM = GOAL_FRAMES * (29 + 29 + 3 + 3 + 3 + 6)
WM_GOAL_DIM = ACTOR_GOAL_DIM + GOAL_FRAMES * 3


class MotionLib:
    heading_mode: str = "pelvis_x"
    decoupled_goal: bool = False

    def __init__(
        self,
        files: list[str],
        kin: G1Kinematics,
        device: str,
        src_fps: float = 30.0,
        clips=None,
        heading_mode: str = "pelvis_x",
        decoupled_goal: bool = False,
    ):
        if heading_mode not in ("pelvis_x", "pelvis_y"):
            raise ValueError(f"Unsupported heading_mode: {heading_mode!r}")
        self.device = device
        self.heading_mode = heading_mode
        self.decoupled_goal = bool(decoupled_goal)
        self.names = [os.path.splitext(os.path.basename(f))[0] for f in files] if clips is None else [c[0] for c in clips]
        ps, qs, js = [], [], []
        lens = []
        for idx, f in enumerate(files):
            raw = torch.tensor(np.loadtxt(f, delimiter=","), dtype=torch.float32) if clips is None else torch.tensor(clips[idx][1], dtype=torch.float32)
            fps = src_fps if clips is None else clips[idx][2]
            if raw.ndim != 2 or raw.shape[0] < 2 or raw.shape[1] != 36 or not torch.isfinite(raw).all() or fps <= 0:
                raise ValueError(f"Invalid motion: {f}")
            p, q_xyzw, j = raw[:, :3], raw[:, 3:7], raw[:, 7:36]
            quat = torch.cat((q_xyzw[:, 3:4], q_xyzw[:, :3]), -1)
            # resample to 50 Hz
            T_src = raw.shape[0]
            dur = (T_src - 1) / fps
            n = int(np.floor(dur / CONTROL_DT)) + 1
            t = torch.arange(n, dtype=torch.float32) * CONTROL_DT * fps
            i0 = torch.clamp(t.floor().long(), max=T_src - 2)
            a = (t - i0.float()).clamp(0, 1)
            p = p[i0] * (1 - a[:, None]) + p[i0 + 1] * a[:, None]
            j = j[i0] * (1 - a[:, None]) + j[i0 + 1] * a[:, None]
            quat = quat_slerp(quat[i0], quat[i0 + 1], a)
            ps.append(p), qs.append(quat), js.append(j)
            lens.append(n)
        self.clip_len = torch.tensor(lens, device=device)
        self.clip_start = torch.cumsum(torch.cat((torch.zeros(1, dtype=torch.long), torch.tensor(lens[:-1], dtype=torch.long))), 0).to(device)  # dtype: one clip gives an empty (float) tensor
        self.clip_end = self.clip_start + self.clip_len - 1  # last valid frame (inclusive)
        self.num_frames = int(sum(lens))
        self.clip_id = torch.cat([torch.full((n,), i, dtype=torch.long) for i, n in enumerate(lens)]).to(device)

        root_p, root_R, root_v, root_w, jq, jqd = [], [], [], [], [], []
        for p, quat, j in zip(ps, qs, js):
            R = quat_to_mat(quat)
            v = _gradient(p, CONTROL_DT)
            qd = _gradient(j, CONTROL_DT)
            # angular velocity (world) by central differences of rotations
            w = torch.zeros_like(p)
            w[1:-1] = so3_log(R[2:] @ R[:-2].transpose(-1, -2)) / (2 * CONTROL_DT)
            w[0] = so3_log(R[1] @ R[0].T) / CONTROL_DT
            w[-1] = so3_log(R[-1] @ R[-2].T) / CONTROL_DT
            root_p.append(p), root_R.append(R), root_v.append(v), root_w.append(w), jq.append(j), jqd.append(qd)
        cat = lambda xs: torch.cat(xs).to(device)  # noqa: E731
        self.root_p, self.root_R, self.root_v, self.root_w = cat(root_p), cat(root_R), cat(root_v), cat(root_w)
        self.q, self.qd = cat(jq), cat(jqd)
        with torch.no_grad():
            bp, bR, bv, bw = [], [], [], []
            for s in range(0, self.num_frames, 65536):
                e = min(s + 65536, self.num_frames)
                out = kin.forward(self.root_p[s:e], self.root_R[s:e], self.root_v[s:e], self.root_w[s:e], self.q[s:e], self.qd[s:e])
                bp.append(out[0]), bR.append(out[1]), bv.append(out[2]), bw.append(out[3])
            self.body_p, self.body_R, self.body_v, self.body_w = torch.cat(bp), torch.cat(bR), torch.cat(bv), torch.cat(bw)
        # per-frame static goal parts: q, qd, root velocities in the root frame
        Rt = self.root_R.transpose(-1, -2)
        self.root_v_local = (Rt @ self.root_v.unsqueeze(-1)).squeeze(-1)
        self.root_w_local = (Rt @ self.root_w.unsqueeze(-1)).squeeze(-1)
        self.root_gz = self.root_R[:, 2, 2]  # -(projected gravity z) of the reference root: g_b = R^T (0,0,-1)
        # 1 s bins
        bin_clip, bin_start = [], []
        for c in range(len(lens)):
            nb = int(np.ceil(lens[c] / BIN_FRAMES))
            for b in range(nb):
                bin_clip.append(c)
                bin_start.append(int(self.clip_start[c]) + b * BIN_FRAMES)
        self.bin_clip = torch.tensor(bin_clip, device=device)
        self.bin_start = torch.tensor(bin_start, device=device)
        self.num_bins = len(bin_start)
        self.frame_bin = torch.zeros(self.num_frames, dtype=torch.long, device=device)
        for b in range(self.num_bins):
            c = bin_clip[b]
            s = bin_start[b]
            e = min(s + BIN_FRAMES, int(self.clip_end[c]) + 1)
            self.frame_bin[s:e] = b
        all_f = torch.arange(self.num_frames, device=device)
        self.valid_trans_frames = all_f[all_f < self.clip_end[self.clip_id]]
        self._amp_trans_cdf: torch.Tensor | None = None
        self._horizon_valid_cache: dict[int, torch.Tensor] = {}

    @staticmethod
    def from_dir(
        path: str,
        kin: G1Kinematics,
        device: str,
        heading_mode: str = "pelvis_x",
        decoupled_goal: bool = False,
    ) -> MotionLib:
        files = sorted(glob.glob(os.path.join(path, "*.csv")))
        if not files:
            raise ValueError(f"No CSV motions in {path}")
        return MotionLib(files, kin, device, heading_mode=heading_mode, decoupled_goal=decoupled_goal)

    @staticmethod
    def from_file(
        path: str,
        kin: G1Kinematics,
        device: str,
        heading_mode: str = "pelvis_x",
        decoupled_goal: bool = False,
    ) -> MotionLib:
        import joblib
        data = joblib.load(path)
        if not isinstance(data, dict) or not data:
            raise ValueError("Motion library must be a nonempty dictionary")
        clips = []
        for name, clip in data.items():
            p, q, j = [np.asarray(clip[k]) for k in ("root_trans_offset", "root_rot", "dof")]
            if p.shape != (len(j), 3) or q.shape != (len(j), 4) or j.shape != (len(j), 29):
                raise ValueError(f"Invalid shapes for {name}")
            norm = np.linalg.norm(q, axis=-1, keepdims=True)
            if not np.isfinite(norm).all() or (norm < 1e-8).any():
                raise ValueError(f"Invalid quaternion for {name}")
            clips.append((name, np.concatenate((p, q / norm, j), axis=-1), clip["fps"]))
        return MotionLib(
            [c[0] for c in clips],
            kin,
            device,
            clips=clips,
            heading_mode=heading_mode,
            decoupled_goal=decoupled_goal,
        )

    def future_frames(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Frames f+1..f+K clamped to the clip's last frame, shape (B, K)."""
        end = self.clip_end[self.clip_id[f]]
        fut = f.unsqueeze(-1) + torch.arange(1, K + 1, device=f.device)
        return torch.minimum(fut, end.unsqueeze(-1))

    def goal_frames(self, f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Strided window f+1, f+1+S, ..., clamped to the clip's last frame, and which slots are recorded."""
        end = self.clip_end[self.clip_id[f]].unsqueeze(-1)
        requested = f.unsqueeze(-1) + 1 + torch.arange(GOAL_FRAMES, device=f.device) * GOAL_STRIDE
        return torch.minimum(requested, end), requested <= end

    def ref_goal(self, f: torch.Tensor) -> torch.Tensor:
        """Reference-only ``actor_goal`` without requiring robot root pose ``(p, R)``.

        When ``self.decoupled_goal`` is True, returns the pure reference heading-relative
        actor goal (identical to ``goal(f, p, R)[0]`` for any robot ``(p, R)``).
        When ``self.decoupled_goal`` is False (legacy checkpoints), evaluates the actor
        goal at the reference root pose ``(root_p[f], root_R[f])``.
        """
        fut, recorded = self.goal_frames(f)
        rec = recorded.unsqueeze(-1)
        qd = torch.where(rec, self.qd[fut], 0.0)
        v = torch.where(rec, self.root_v_local[fut], 0.0)
        w = torch.where(rec, self.root_w_local[fut], 0.0)
        H_ref = yaw_mat(self.root_R[f], mode=self.heading_mode)
        Ht = H_ref.transpose(-1, -2).unsqueeze(-3)
        dp = (Ht @ (self.root_p[fut] - self.root_p[f].unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)
        if self.decoupled_goal:
            ori = mat_to_6d(Ht @ self.root_R[fut])
        else:
            rRt = self.root_R[f].transpose(-1, -2).unsqueeze(-3)
            ori = mat_to_6d(rRt @ self.root_R[fut])
        return torch.cat((self.q[fut], qd * 0.1, dp, v, w, ori), -1).flatten(-2)

    def goal(self, f: torch.Tensor, p: torch.Tensor, R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(actor_goal, wm_goal)`` from a strided window of future reference frames.

        Legacy mode (``decoupled_goal=False``):
            Actor goal uses robot-relative orientation ``mat_to_6d(R^T @ root_R[fut])``;
            ``wm_goal`` (critic only) adds robot-relative position ``R^T @ (root_p[fut] - p)``.
        Decoupled mode (``decoupled_goal=True``):
            Actor goal uses pure reference heading-relative orientation
            ``mat_to_6d(H_ref^T @ root_R[fut])`` (zero dependence on robot ``(p, R)``);
            ``wm_goal`` (critic only) adds heading-aligned height-anchored relative position
            ``R^T @ ((0, 0, rp_z - p_z) + dR @ (root_p[fut] - rp))`` where ``dR = H_rob @ H_ref^T``
            (100% invariant to world xy shift and global yaw).
        Slots beyond the clip hold the final pose with zero velocity.
        """
        fut, recorded = self.goal_frames(f)  # (B,N)
        rec = recorded.unsqueeze(-1)
        qd = torch.where(rec, self.qd[fut], 0.0)
        v = torch.where(rec, self.root_v_local[fut], 0.0)
        w = torch.where(rec, self.root_w_local[fut], 0.0)
        H_ref = yaw_mat(self.root_R[f], mode=self.heading_mode)
        Ht = H_ref.transpose(-1, -2).unsqueeze(-3)
        rp = self.root_p[f]
        dp = (Ht @ (self.root_p[fut] - rp.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)
        Rt = R.transpose(-1, -2).unsqueeze(-3)
        if self.decoupled_goal:
            ori = mat_to_6d(Ht @ self.root_R[fut])
            H_rob = yaw_mat(R, mode=self.heading_mode)
            dz = torch.cat((torch.zeros_like(p[..., :2]), rp[..., 2:3] - p[..., 2:3]), -1)
            rel_pos = (Rt @ dz.unsqueeze(-2).unsqueeze(-1)).squeeze(-1) + (
                (R.transpose(-1, -2) @ H_rob).unsqueeze(-3) @ dp.unsqueeze(-1)
            ).squeeze(-1)
        else:
            ori = mat_to_6d(Rt @ self.root_R[fut])
            rel_pos = (Rt @ (self.root_p[fut] - p.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)
        actor = torch.cat((self.q[fut], qd * 0.1, dp, v, w, ori), -1).flatten(-2)
        return actor, torch.cat((actor, rel_pos.flatten(-2)), -1)

    def ref_state(self, f: torch.Tensor):
        return self.root_p[f], self.root_R[f], self.root_v[f], self.root_w[f], self.q[f], self.qd[f]

    def set_amp_sampling_weights(
        self,
        *,
        slal_weight: float = 1.0,
        getup_weight: float = 1.0,
    ) -> dict[str, float]:
        """Configure weighted sampling for :meth:`sample_amp_transitions` (e.g. downweight tiled SLAL loops).

        Returns effective sampling fractions ``{"slal_frac", "getup_frac", "other_frac"}``.
        """
        if slal_weight < 0.0 or getup_weight < 0.0:
            raise ValueError(f"AMP sampling weights must be >= 0, got slal={slal_weight}, getup={getup_weight}")
        valid = getattr(self, "valid_trans_frames", None)
        if valid is None:
            all_f = torch.arange(self.num_frames, device=self.root_p.device)
            valid = all_f[all_f < self.clip_end[self.clip_id]]
            self.valid_trans_frames = valid
        if valid.numel() == 0:
            raise ValueError("MotionLib has no valid consecutive frame pairs for AMP transitions")

        dev = valid.device
        is_slal_clip = torch.tensor([n.lower().startswith("slal") for n in self.names], dtype=torch.bool, device=dev)
        is_getup_clip = torch.tensor(
            [(not n.lower().startswith("slal")) and ("getup" in n.lower()) for n in self.names],
            dtype=torch.bool,
            device=dev,
        )
        w_clip = torch.ones(len(self.names), dtype=torch.float64, device=dev)
        w_clip = torch.where(is_slal_clip, torch.full_like(w_clip, float(slal_weight)), w_clip)
        w_clip = torch.where(is_getup_clip, torch.full_like(w_clip, float(getup_weight)), w_clip)

        vcid = self.clip_id[valid]
        w_frame = w_clip[vcid]
        w_sum = float(w_frame.sum().item())
        if w_sum <= 0.0:
            raise ValueError("Total AMP transition sampling weight is zero")

        if slal_weight == 1.0 and getup_weight == 1.0:
            self._amp_trans_cdf = None
        else:
            cdf = torch.cumsum(w_frame, dim=0) / w_sum
            cdf[-1] = 1.0
            self._amp_trans_cdf = cdf

        slal_w = float(w_frame[is_slal_clip[vcid]].sum().item()) / w_sum
        getup_w = float(w_frame[is_getup_clip[vcid]].sum().item()) / w_sum
        return {
            "slal_frac": slal_w,
            "getup_frac": getup_w,
            "other_frac": max(0.0, 1.0 - slal_w - getup_w),
        }

    def sample_amp_transitions(self, B: int, generator: torch.Generator | None = None) -> torch.Tensor:
        """Sample ``B`` intra-clip consecutive expert transitions ``[phi(f), phi(f+1)]`` of shape ``(B, 220)``."""
        from .mdp import amp_transition_features

        valid = getattr(self, "valid_trans_frames", None)
        if valid is None:
            all_f = torch.arange(self.num_frames, device=self.root_p.device)
            valid = all_f[all_f < self.clip_end[self.clip_id]]
            self.valid_trans_frames = valid
        if valid.numel() == 0:
            raise ValueError("MotionLib has no valid consecutive frame pairs for AMP transitions")
        cdf = getattr(self, "_amp_trans_cdf", None)
        if cdf is not None:
            if generator is None:
                u = torch.rand(B, device=valid.device, dtype=torch.float64)
            else:
                u = torch.rand(B, device=valid.device, dtype=torch.float64, generator=generator)
            idx = torch.searchsorted(cdf, u, right=False).clamp(max=valid.numel() - 1)
        elif generator is None:
            idx = torch.randint(0, valid.numel(), (B,), device=valid.device)
        else:
            idx = torch.randint(0, valid.numel(), (B,), device=valid.device, generator=generator)
        f0 = valid[idx]
        f1 = f0 + 1
        return amp_transition_features(
            self.ref_state(f0),
            self.body_p[f0],
            self.ref_state(f1),
            self.body_p[f1],
            heading_mode=self.heading_mode,
        )

    def sample_valid_horizon_frames(
        self,
        B: int,
        horizon: int,
        exclude_clip: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample ``B`` frame indices ``f`` satisfying ``f + horizon <= clip_end[clip_id[f]]``.

        When ``exclude_clip`` is provided and the library has >1 eligible clip, prefers frames
        from a different clip than ``exclude_clip`` (falling back gracefully if a single clip).
        """
        cache = getattr(self, "_horizon_valid_cache", None)
        if cache is None:
            cache = {}
            self._horizon_valid_cache = cache
        valid = cache.get(int(horizon))
        if valid is None:
            all_f = torch.arange(self.num_frames, device=self.root_p.device)
            valid = all_f[all_f + int(horizon) <= self.clip_end[self.clip_id]]
            if valid.numel() == 0:
                valid = all_f[all_f < self.clip_end[self.clip_id]]
            cache[int(horizon)] = valid
        if valid.numel() == 0:
            raise ValueError("MotionLib has no valid frames")
        if generator is None:
            idx = torch.randint(0, valid.numel(), (B,), device=valid.device)
        else:
            idx = torch.randint(0, valid.numel(), (B,), device=valid.device, generator=generator)
        f = valid[idx]
        if exclude_clip is not None and len(self.names) > 1:
            same = self.clip_id[f] == exclude_clip
            if same.any():
                if generator is None:
                    idx2 = torch.randint(0, valid.numel(), (B,), device=valid.device)
                else:
                    idx2 = torch.randint(0, valid.numel(), (B,), device=valid.device, generator=generator)
                f = torch.where(same, valid[idx2], f)
        return f

    def sample_cross_height_horizon_frames(
        self,
        B: int,
        horizon: int,
        *,
        source_pz: torch.Tensor | None = None,
        source_f: torch.Tensor | None = None,
        low_height: float = 0.50,
        high_height: float = 0.65,
        cross_prob: float = 0.50,
        exclude_clip: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample ``B`` valid target frames with stratified cross-height pairing (low <-> high).

        With probability ``cross_prob``:
          - low-posture sources (``pz < low_height``, e.g. kneeling/all-fours/supine) are paired
            with high-posture targets (``pz > high_height``, e.g. standing/walking/running);
          - high-posture sources (``pz > high_height``) are paired with low-posture targets
            (``pz < low_height``).
        All remaining entries (or when a height bucket is empty in the library) fall back to
        uniform :meth:`sample_valid_horizon_frames`.
        """
        f_unif = self.sample_valid_horizon_frames(B, horizon, exclude_clip=exclude_clip, generator=generator)
        if cross_prob <= 0.0 or (source_pz is None and source_f is None):
            return f_unif
        if source_pz is None:
            assert source_f is not None
            pz_src = self.root_p[source_f][..., 2]
        else:
            pz_src = source_pz

        hcache = getattr(self, "_cross_height_cache", None)
        if hcache is None:
            hcache = {}
            self._cross_height_cache = hcache
        key = (int(horizon), round(float(low_height), 4), round(float(high_height), 4))
        buckets = hcache.get(key)
        if buckets is None:
            valid = self._horizon_valid_cache[int(horizon)]
            pz_v = self.root_p[valid][..., 2]
            v_low = valid[pz_v < float(low_height)]
            v_high = valid[pz_v > float(high_height)]
            buckets = (v_low, v_high)
            hcache[key] = buckets
        v_low, v_high = buckets

        dev = f_unif.device
        if generator is None:
            do_cross = torch.rand(B, device=dev) < float(cross_prob)
        else:
            do_cross = torch.rand(B, device=dev, generator=generator) < float(cross_prob)

        def _draw_bucket(bucket: torch.Tensor) -> torch.Tensor:
            if generator is None:
                i1 = torch.randint(0, bucket.numel(), (B,), device=dev)
            else:
                i1 = torch.randint(0, bucket.numel(), (B,), device=dev, generator=generator)
            fb = bucket[i1]
            if exclude_clip is not None and len(self.names) > 1:
                same = self.clip_id[fb] == exclude_clip
                if same.any():
                    if generator is None:
                        i2 = torch.randint(0, bucket.numel(), (B,), device=dev)
                    else:
                        i2 = torch.randint(0, bucket.numel(), (B,), device=dev, generator=generator)
                    fb = torch.where(same, bucket[i2], fb)
            return fb

        f_out = f_unif
        if v_high.numel() > 0:
            want_high = do_cross & (pz_src < float(low_height))
            if want_high.any():
                f_out = torch.where(want_high, _draw_bucket(v_high), f_out)
        if v_low.numel() > 0:
            want_low = do_cross & (pz_src > float(high_height))
            if want_low.any():
                f_out = torch.where(want_low, _draw_bucket(v_low), f_out)
        return f_out


def _gradient(x: torch.Tensor, dt: float) -> torch.Tensor:
    g = torch.zeros_like(x)
    g[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
    g[0] = (x[1] - x[0]) / dt
    g[-1] = (x[-1] - x[-2]) / dt
    return g
