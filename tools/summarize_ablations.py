"""Summarize and plot SuperMimic decoupled spherical-latent ablation runs.

Reads multiple ``probe_report.json`` (produced by ``tools/eval_latent_probe.py``) and
``train_log.csv`` (produced by ``supermimic/train.py``) files across ablation runs
(``A0``, ``A1``, ``A2``, ...), prints a clean Markdown comparison table, saves
``summary.md`` and ``summary.json``, and generates matplotlib comparison plots:

- ``training_curves.png``: Training episode return, imagined reward/survival, world-model error,
  and (when logged) spherical uniformity loss.
- ``offline_replay_comparison.png``: Online vs Offline 50 Hz (``hold=1``) vs Offline 12.5 Hz
  (``hold=4``) heading-invariant normalized return and survival rate / failed clips.
- ``margin_penetration.png``: Isotropic & directed adversarial survival rate and normalized
  tracking return vs cosine margin ``d`` with 95% survival and 0.70 return thresholds.
- ``margin_errors.png``: Isotropic & directed height error (cm) and tilt error (deg) vs ``d``.
- ``latent_geometry.png``: Singular value spectrum (explained variance), cumulative explained
  variance, and inter-clip / nearest-neighbor / temporal cosine-distance structure.
- ``ablation_dashboard.png``: 2x2 executive summary combining the four headline comparisons.

Usage examples:
    python tools/summarize_ablations.py A0=results/A0 A1=results/A1 A2=results/A2 \\
        --out_dir results/ablation_summary

    python tools/summarize_ablations.py logs/A0 logs/A1 logs/A2 \\
        --labels "A0 Legacy" "A1 Decoupled+Sphere" "A2 +Noise+Unif+ZOH" \\
        --out_dir results/ablation_summary

    python tools/summarize_ablations.py --runs_dir results/ablations --out_dir results/summary
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import dataclass
from typing import Any

import numpy as np

# Match tools/plot.py clean visual language, extended to 10 distinct colorblind-friendly series.
PALETTE = [
    "#2a78d6",  # blue
    "#eb6834",  # vermilion
    "#1baf7a",  # emerald
    "#eda100",  # amber
    "#7c4dff",  # violet
    "#d63384",  # magenta
    "#0097a7",  # teal
    "#795548",  # brown
    "#5c6bc0",  # indigo
    "#558b2f",  # olive
]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "h"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
REF = "#8a8984"
WARN = "#c62828"


@dataclass
class RunRecord:
    label: str
    source_path: str
    probe: dict[str, Any] | None
    train_rows: list[dict[str, float]]
    probe_path: str | None
    train_log_path: str | None


def _safe_float(val: Any) -> float:
    try:
        v = float(val)
        return v if math.isfinite(v) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _read_train_log(path: str | None) -> list[dict[str, float]]:
    if not path or not os.path.isfile(path):
        return []
    rows: list[dict[str, float]] = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            if not raw:
                continue
            parsed = {k.strip(): _safe_float(v) for k, v in raw.items() if k is not None}
            if "iteration" in parsed and math.isfinite(parsed["iteration"]):
                rows.append(parsed)
    rows.sort(key=lambda r: r["iteration"])
    return rows


def _read_json(path: str | None) -> dict[str, Any] | None:
    if not path or not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def _find_probe_json(entry: str) -> str | None:
    if os.path.isfile(entry) and entry.endswith(".json"):
        return entry
    if os.path.isdir(entry):
        for cand in ("probe_report.json", "latent_probe.json"):
            p = os.path.join(entry, cand)
            if os.path.isfile(p):
                return p
    return None


def _find_train_csv(entry: str, probe: dict[str, Any] | None) -> str | None:
    if os.path.isfile(entry) and entry.endswith(".csv"):
        return entry
    base_dir = os.path.dirname(entry) if os.path.isfile(entry) else entry
    for cand in (
        os.path.join(base_dir, "train_log.csv"),
        os.path.join(os.path.dirname(base_dir), "train_log.csv"),
    ):
        if os.path.isfile(cand):
            return cand
    # Also check the checkpoint's parent directory recorded in probe_report.json.
    if probe and "checkpoint" in probe and probe["checkpoint"].get("path"):
        ckpt_dir = os.path.dirname(probe["checkpoint"]["path"])
        cand = os.path.join(ckpt_dir, "train_log.csv")
        if os.path.isfile(cand):
            return cand
    return None


def discover_runs(
    run_specs: list[str],
    *,
    runs_dir: str | None = None,
    labels: list[str] | None = None,
    train_logs: list[str] | None = None,
) -> list[RunRecord]:
    """Load run records from explicit specs (``PATH`` or ``LABEL=PATH``) and/or ``--runs_dir``."""
    specs = list(run_specs)
    if runs_dir:
        if not os.path.isdir(runs_dir):
            raise FileNotFoundError(f"--runs_dir does not exist: {runs_dir}")
        for name in sorted(os.listdir(runs_dir)):
            sub = os.path.join(runs_dir, name)
            if os.path.isdir(sub) and (
                os.path.isfile(os.path.join(sub, "probe_report.json"))
                or os.path.isfile(os.path.join(sub, "train_log.csv"))
            ):
                specs.append(f"{name}={sub}")

    if not specs:
        raise ValueError("No runs provided. Pass run directories / probe_report.json paths or --runs_dir.")
    if labels is not None and len(labels) != len(specs):
        raise ValueError(f"--labels length ({len(labels)}) must match number of runs ({len(specs)})")
    if train_logs is not None and len(train_logs) != len(specs):
        raise ValueError(f"--train_logs length ({len(train_logs)}) must match number of runs ({len(specs)})")

    records: list[RunRecord] = []
    for idx, spec in enumerate(specs):
        if "=" in spec and not os.path.exists(spec):
            inferred_label, path = spec.split("=", 1)
        else:
            path = spec
            norm = os.path.normpath(path)
            inferred_label = (
                os.path.basename(os.path.dirname(norm))
                if os.path.isfile(norm) and os.path.basename(norm) in ("probe_report.json", "train_log.csv")
                else os.path.splitext(os.path.basename(norm))[0]
            )
        label = labels[idx] if labels is not None else inferred_label
        probe_path = _find_probe_json(path)
        probe = _read_json(probe_path)
        tlog_path = train_logs[idx] if train_logs is not None else _find_train_csv(path, probe)
        train_rows = _read_train_log(tlog_path)
        records.append(
            RunRecord(
                label=label,
                source_path=os.path.abspath(path),
                probe=probe,
                train_rows=train_rows,
                probe_path=probe_path,
                train_log_path=tlog_path,
            )
        )
    return records


# ---------------------------------------------------------------------------
# Metric extraction & Markdown summary tables
# ---------------------------------------------------------------------------


def _fmt_num(v: float | None, fmt: str = ".3f", na: str = "—") -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return na
    return format(v, fmt)


def _fmt_pct(v: float | None, fmt: str = ".1f", na: str = "—") -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return na
    return f"{format(100.0 * v, fmt)}%"


def _fmt_fail(suite_dict: dict[str, Any] | None) -> str:
    if not suite_dict:
        return "—"
    return f"{int(suite_dict['n_failed'])}/{int(suite_dict['num_clips'])}"


def _config_tag(probe: dict[str, Any] | None) -> str:
    if not probe or "checkpoint" not in probe:
        return "—"
    ck = probe["checkpoint"]
    lat = "sph" if ck.get("latent_mode") == "sphere" else "tanh"
    hd = "py" if ck.get("heading_mode") == "pelvis_y" else "px"
    parts = [f"{lat}/d{ck.get('z_dim', 32)}", hd]
    parts.append("dec" if ck.get("decoupled_goal") else "cpl")
    hold = str(ck.get("z_hold_choices", "1"))
    if hold != "1":
        parts.append(f"h{hold}")
    noise = float(ck.get("z_noise_cos", 0.0))
    if noise > 0:
        parts.append(f"n{noise:g}")
    unif = float(ck.get("z_unif_weight", 0.0))
    if unif > 0:
        parts.append(f"u{unif:g}")
    return " ".join(parts)


def _row_at_margin(rows: list[dict[str, Any]] | None, target_d: float = 0.08) -> dict[str, Any] | None:
    if not rows:
        return None
    best = min(rows, key=lambda r: abs(float(r["margin_d"]) - target_d))
    if abs(float(best["margin_d"]) - target_d) > 0.03:
        return None
    return best


def extract_summary_row(rec: RunRecord, ref_margin: float = 0.08) -> dict[str, Any]:
    p = rec.probe or {}
    ck = p.get("checkpoint", {})
    on = p.get("online_eval")
    off = p.get("offline_replay", {})
    h1 = off.get("hold_1_50hz")
    h4 = off.get("hold_4_12p5hz")
    mp = p.get("margin_probe")
    geo = p.get("geometry")

    iso_rows = mp["modes"]["isotropic"] if mp and "modes" in mp else None
    dir_rows = mp["modes"]["directed"] if mp and "modes" in mp else None
    iso_ref = _row_at_margin(iso_rows, ref_margin)
    dir_ref = _row_at_margin(dir_rows, ref_margin)

    last_tr = rec.train_rows[-1] if rec.train_rows else None
    it = ck.get("iteration")
    if (it is None or it < 0) and last_tr:
        it = int(last_tr["iteration"])

    return {
        "label": rec.label,
        "config": _config_tag(rec.probe),
        "iteration": it,
        "online_hi_ret": on["norm_return_hi"] if on else None,
        "online_global_ret": on["norm_return_global"] if on else None,
        "online_fail": _fmt_fail(on),
        "online_n_failed": on["n_failed"] if on else None,
        "online_num_clips": on["num_clips"] if on else None,
        "online_pos_cm": 100.0 * on["mean_body_pos_err_m"] if on else None,
        "online_ori_deg": on["mean_body_ori_err_deg"] if on else None,
        "off50_hi_ret": h1["norm_return_hi"] if h1 else None,
        "off50_fail": _fmt_fail(h1),
        "off50_n_failed": h1["n_failed"] if h1 else None,
        "off12_hi_ret": h4["norm_return_hi"] if h4 else None,
        "off12_fail": _fmt_fail(h4),
        "off12_n_failed": h4["n_failed"] if h4 else None,
        "has_margin_probe": mp is not None,
        "safe_margin_iso": mp.get("safe_margin_iso") if mp else None,
        "safe_margin_dir": mp.get("safe_margin_dir") if mp else None,
        "safe_margin_min": mp.get("safe_margin_min") if mp else None,
        "iso_ref_surv": iso_ref["survival_rate"] if iso_ref else None,
        "iso_ref_ret": iso_ref["norm_return_hi"] if iso_ref else None,
        "dir_ref_surv": dir_ref["survival_rate"] if dir_ref else None,
        "dir_ref_ret": dir_ref["norm_return_hi"] if dir_ref else None,
        "eff_rank": geo["effective_rank"] if geo else None,
        "eff_rank_ratio": geo["effective_rank_ratio"] if geo else None,
        "eff_rank_centered": geo["effective_rank_centered"] if geo else None,
        "z_dim": geo["z_dim"] if geo else ck.get("z_dim"),
        "mrl": geo["mean_resultant_length"] if geo else None,
        "unif_loss_t2": geo["uniformity_loss_t2"] if geo else None,
        "inter_clip_d_mean": geo["pairwise_cosine_dist"]["inter_clip"]["mean"] if geo else None,
        "inter_clip_nn_p50": geo["pairwise_cosine_dist"]["inter_clip_nn"]["p50"] if geo else None,
        "dt1_mean": geo["temporal_smoothness"]["dt1_20ms"]["mean"] if geo else None,
        "dt4_mean": geo["temporal_smoothness"]["dt4_80ms"]["mean"] if geo else None,
        "sep_vs_dt4": geo.get("separation_vs_dt4_ratio") if geo else None,
        "train_wall_h": last_tr.get("wall_h") if last_tr else None,
        "train_ep_ret": last_tr.get("ep_ret_norm") if last_tr else None,
        "train_imag_rew": last_tr.get("imag_rew") if last_tr else None,
        "train_wm_err8": last_tr.get("wm_err8") if last_tr else None,
    }


def build_markdown_summary(records: list[RunRecord], ref_margin: float = 0.08) -> tuple[str, list[dict[str, Any]]]:
    """Build headline + detailed Markdown comparison tables across all runs."""
    rows = [extract_summary_row(r, ref_margin=ref_margin) for r in records]
    lines: list[str] = [
        "# SuperMimic Decoupled Spherical-Latent Ablation Summary",
        "",
        "## Headline FSM-Prior Readiness Comparison",
        "",
        f"| Run | Config | Iter | Online HI | Online Fail | Off-50Hz HI | Off-50Hz Fail | Off-12.5Hz HI | Off-12.5Hz Fail | Safe `d` (Iso) | Safe `d` (Dir) | Iso@{ref_margin:g} (Surv/Ret) | Dir@{ref_margin:g} (Surv/Ret) | EffRank | Inter-`d` | `dt4`-`d` |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        it_s = f"{int(r['iteration'])}" if r["iteration"] is not None else "—"
        iso_ref_s = (
            f"{_fmt_pct(r['iso_ref_surv'], '.0f')}/{_fmt_num(r['iso_ref_ret'], '.2f')}"
            if r["iso_ref_surv"] is not None
            else "—"
        )
        dir_ref_s = (
            f"{_fmt_pct(r['dir_ref_surv'], '.0f')}/{_fmt_num(r['dir_ref_ret'], '.2f')}"
            if r["dir_ref_surv"] is not None
            else "—"
        )
        er_s = (
            f"{r['eff_rank']:.1f}/{int(r['z_dim'])} ({100.0 * r['eff_rank_ratio']:.0f}%)"
            if r["eff_rank"] is not None and r["z_dim"]
            else "—"
        )
        safe_na = "N/A" if r["has_margin_probe"] else "—"
        lines.append(
            f"| **{r['label']}** | `{r['config']}` | {it_s} | {_fmt_num(r['online_hi_ret'])} | {r['online_fail']} | "
            f"{_fmt_num(r['off50_hi_ret'])} | {r['off50_fail']} | {_fmt_num(r['off12_hi_ret'])} | {r['off12_fail']} | "
            f"{_fmt_num(r['safe_margin_iso'], '.2f', safe_na)} | {_fmt_num(r['safe_margin_dir'], '.2f', safe_na)} | "
            f"{iso_ref_s} | {dir_ref_s} | {er_s} | {_fmt_num(r['inter_clip_d_mean'])} | {_fmt_num(r['dt4_mean'], '.4f')} |"
        )

    lines += [
        "",
        "## Detailed Tracking & Latent Geometry Diagnostics",
        "",
        "| Run | Online Global | Pos Err (cm) | Ori Err (deg) | ΔOff50 vs On | ΔOff12 vs Off50 | EffRank (Cent) | MRL | Unif(t=2) | NN Inter-`d` p50 | Sep/`dt4` | Train Ret | WM err8 | Wall (h) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        d_off50 = (
            r["off50_hi_ret"] - r["online_hi_ret"]
            if (r["off50_hi_ret"] is not None and r["online_hi_ret"] is not None)
            else None
        )
        d_off12 = (
            r["off12_hi_ret"] - r["off50_hi_ret"]
            if (r["off12_hi_ret"] is not None and r["off50_hi_ret"] is not None)
            else None
        )
        lines.append(
            f"| **{r['label']}** | {_fmt_num(r['online_global_ret'])} | {_fmt_num(r['online_pos_cm'], '.2f')} | "
            f"{_fmt_num(r['online_ori_deg'], '.2f')} | {_fmt_num(d_off50, '+.3f')} | {_fmt_num(d_off12, '+.3f')} | "
            f"{_fmt_num(r['eff_rank_centered'], '.1f')} | {_fmt_num(r['mrl'])} | {_fmt_num(r['unif_loss_t2'], '.2f')} | "
            f"{_fmt_num(r['inter_clip_nn_p50'])} | {_fmt_num(r['sep_vs_dt4'], '.1f')}x | "
            f"{_fmt_num(r['train_ep_ret'])} | {_fmt_num(r['train_wm_err8'], '.4f')} | {_fmt_num(r['train_wall_h'], '.2f')} |"
        )

    lines += [
        "",
        "_Safe margin `d`: largest cosine distance achieving >= 95% survival and >= 0.70 heading-invariant normalized return._",
        "",
    ]
    return "\n".join(lines), rows


# ---------------------------------------------------------------------------
# Matplotlib plotting helpers
# ---------------------------------------------------------------------------


def _style_ax(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURF)
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, fontweight="bold", pad=8)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.grid(True, color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9c8c2")
    ax.tick_params(colors=INK2, labelsize=8.5)


def _smooth(vals: list[float], window: int = 10) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0 or window <= 1:
        return arr
    out = np.empty_like(arr)
    for i in range(arr.size):
        seg = arr[max(0, i - window + 1) : i + 1]
        finite = seg[np.isfinite(seg)]
        out[i] = float(np.mean(finite)) if finite.size > 0 else float("nan")
    return out


def _color_of(idx: int) -> str:
    return PALETTE[idx % len(PALETTE)]


def _marker_of(idx: int) -> str:
    return MARKERS[idx % len(MARKERS)]


def plot_training_curves(records: list[RunRecord], out_dir: str, *, x_axis: str = "iteration", dpi: int = 150) -> str | None:
    with_logs = [(i, r) for i, r in enumerate(records) if r.train_rows]
    if not with_logs:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    has_unif = any(
        any(math.isfinite(row.get("z_unif", float("nan"))) and row.get("z_unif", 0.0) != 0.0 for row in r.train_rows)
        for _, r in with_logs
    )
    n_panels = 5 if has_unif else 4
    ncols = 3 if has_unif else 2
    nrows = 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.0 * nrows), facecolor=SURF)
    axes_flat = axes.ravel()

    xlabel = {
        "iteration": "Training iteration",
        "wall_h": "Wall-clock time (h)",
        "sim_steps": "Simulator steps (M)",
    }[x_axis]

    panels = [
        ("ep_ret_norm", "(a) Training Episode Normalized Return", "ep_ret_norm", (0.0, 1.0)),
        ("imag_rew", "(b) Imagined Rollout Reward", "imag_rew", None),
        ("imag_survival", "(c) Imagined Rollout Survival", "survival", (0.0, 1.05)),
        ("wm_err8", "(d) World-Model 8-Step Error", "wm_err8 (log)", None),
    ]
    if has_unif:
        panels.append(("z_unif", "(e) Spherical Uniformity Loss", "L_unif", None))

    for p_idx, (col, title, ylabel, ylim) in enumerate(panels):
        ax = axes_flat[p_idx]
        _style_ax(ax, title, xlabel, ylabel)
        for run_idx, rec in with_logs:
            xs, ys = [], []
            for row in rec.train_rows:
                xv = row.get(x_axis, float("nan"))
                yv = row.get(col, float("nan"))
                # Skip initial wm-only zero placeholders for policy curves
                if col in ("imag_rew", "imag_survival", "z_unif") and row.get("pi_loss", 0.0) == 0.0:
                    continue
                if math.isfinite(xv) and math.isfinite(yv):
                    xs.append(xv / 1e6 if x_axis == "sim_steps" else xv)
                    ys.append(yv)
            if not xs:
                continue
            ys_s = _smooth(ys, window=8)
            ax.plot(xs, ys_s, color=_color_of(run_idx), lw=2.0, label=rec.label)
        if col == "wm_err8":
            ax.set_yscale("log")
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.legend(fontsize=8, frameon=False, loc="best")

    for j in range(n_panels, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.tight_layout()
    out_path = os.path.join(out_dir, "training_curves.png")
    fig.savefig(out_path, dpi=dpi, facecolor=SURF)
    plt.close(fig)
    return out_path


def plot_offline_replay(records: list[RunRecord], out_dir: str, *, dpi: int = 150) -> str | None:
    eligible = [
        (i, r)
        for i, r in enumerate(records)
        if r.probe and ("online_eval" in r.probe or "offline_replay" in r.probe)
    ]
    if not eligible:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(max(10.5, 1.9 * len(eligible) + 4.5), 4.6), facecolor=SURF)
    labels = [r.label for _, r in eligible]
    x = np.arange(len(eligible))
    width = 0.26

    series_spec = [
        ("Online (native)", lambda p: p.get("online_eval"), "#2a78d6"),
        ("Offline z_ref (50 Hz)", lambda p: p.get("offline_replay", {}).get("hold_1_50hz"), "#1baf7a"),
        ("Offline z_ref (12.5 Hz)", lambda p: p.get("offline_replay", {}).get("hold_4_12p5hz"), "#eb6834"),
    ]

    _style_ax(axes[0], "(a) Online vs Pure Offline z_ref Replay — HI Return", "", "Heading-invariant normalized return")
    _style_ax(axes[1], "(b) Online vs Pure Offline z_ref Replay — Survival Rate", "", "Clip survival rate (%)")

    for s_idx, (sname, getter, color) in enumerate(series_spec):
        offset = (s_idx - 1) * width
        rets, survs, fail_txt = [], [], []
        for _, rec in eligible:
            d = getter(rec.probe or {})
            if d:
                rets.append(float(d["norm_return_hi"]))
                survs.append(100.0 * float(d["survival_rate"]))
                fail_txt.append(f"{int(d['n_failed'])}")
            else:
                rets.append(0.0)
                survs.append(0.0)
                fail_txt.append("")
        b0 = axes[0].bar(x + offset, rets, width=width, color=color, edgecolor=SURF, linewidth=0.8, label=sname)
        b1 = axes[1].bar(x + offset, survs, width=width, color=color, edgecolor=SURF, linewidth=0.8, label=sname)
        for rect, val in zip(b0, rets):
            if val > 0:
                axes[0].text(rect.get_x() + rect.get_width() / 2, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK)
        for rect, val, nf in zip(b1, survs, fail_txt):
            if nf != "":
                axes[1].text(rect.get_x() + rect.get_width() / 2, val + 1.5, f"{val:.0f}%\n({nf}f)", ha="center", va="bottom", fontsize=7.0, color=INK)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
        ax.legend(fontsize=8, frameon=False, loc="lower right")
    axes[0].set_ylim(0.0, 1.12)
    axes[1].set_ylim(0.0, 118.0)
    axes[1].axhline(95.0, color=REF, lw=1.0, ls="--")

    fig.tight_layout()
    out_path = os.path.join(out_dir, "offline_replay_comparison.png")
    fig.savefig(out_path, dpi=dpi, facecolor=SURF)
    plt.close(fig)
    return out_path


def plot_margin_penetration(records: list[RunRecord], out_dir: str, *, dpi: int = 150) -> tuple[str | None, str | None]:
    eligible = [(i, r) for i, r in enumerate(records) if r.probe and "margin_probe" in r.probe]
    if not eligible:
        return None, None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Main 2x2 survival + tracking return plot
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), facecolor=SURF)
    specs = [
        (axes[0, 0], "isotropic", "survival_rate", 100.0, "(a) Isotropic Perturbation — Survival Rate", "Survival rate (%)", 95.0, (0, 106)),
        (axes[0, 1], "isotropic", "norm_return_hi", 1.0, "(b) Isotropic Perturbation — Tracking Return", "HI normalized return", 0.70, (0, 1.05)),
        (axes[1, 0], "directed", "survival_rate", 100.0, "(c) Directed Adversarial — Survival Rate", "Survival rate (%)", 95.0, (0, 106)),
        (axes[1, 1], "directed", "norm_return_hi", 1.0, "(d) Directed Adversarial — Tracking Return", "HI normalized return", 0.70, (0, 1.05)),
    ]

    for ax, mode_key, metric_key, scale, title, ylabel, thresh, ylim in specs:
        _style_ax(ax, title, "Cosine distance margin d = 1 - cos(z, z_ref)", ylabel)
        ax.axhline(thresh, color=WARN, lw=1.1, ls="--", alpha=0.75, zorder=1)
        for run_idx, rec in eligible:
            mp = rec.probe["margin_probe"]
            rows = mp["modes"].get(mode_key, [])
            if not rows:
                continue
            xs = [float(r["margin_d"]) for r in rows]
            ys = [scale * float(r[metric_key]) for r in rows]
            safe_key = "safe_margin_iso" if mode_key == "isotropic" else "safe_margin_dir"
            sd = mp.get(safe_key)
            tag = f"{rec.label} (safe={sd:.2f})" if sd is not None else f"{rec.label} (safe=N/A)"
            ax.plot(
                xs,
                ys,
                color=_color_of(run_idx),
                marker=_marker_of(run_idx),
                ms=5.0,
                lw=2.0,
                mec=SURF,
                mew=0.8,
                label=tag,
                zorder=3,
            )
        ax.set_ylim(*ylim)
        ax.legend(fontsize=8, frameon=False, loc="lower left")

    fig.tight_layout()
    main_path = os.path.join(out_dir, "margin_penetration.png")
    fig.savefig(main_path, dpi=dpi, facecolor=SURF)
    plt.close(fig)

    # Secondary 2x2 height & tilt error plot
    fig2, axes2 = plt.subplots(2, 2, figsize=(12.2, 8.0), facecolor=SURF)
    err_specs = [
        (axes2[0, 0], "isotropic", "mean_height_err_m", 100.0, "(a) Isotropic — Mean Height Error", "Height error |Δz| (cm)"),
        (axes2[0, 1], "isotropic", "mean_tilt_err_deg", 1.0, "(b) Isotropic — Mean Root Tilt Error", "Tilt error (deg)"),
        (axes2[1, 0], "directed", "mean_height_err_m", 100.0, "(c) Directed Adversarial — Mean Height Error", "Height error |Δz| (cm)"),
        (axes2[1, 1], "directed", "mean_tilt_err_deg", 1.0, "(d) Directed Adversarial — Mean Root Tilt Error", "Tilt error (deg)"),
    ]
    for ax, mode_key, metric_key, scale, title, ylabel in err_specs:
        _style_ax(ax, title, "Cosine distance margin d", ylabel)
        for run_idx, rec in eligible:
            rows = rec.probe["margin_probe"]["modes"].get(mode_key, [])
            if not rows:
                continue
            xs = [float(r["margin_d"]) for r in rows]
            ys = [scale * float(r[metric_key]) for r in rows]
            ax.plot(
                xs,
                ys,
                color=_color_of(run_idx),
                marker=_marker_of(run_idx),
                ms=4.5,
                lw=1.9,
                label=rec.label,
            )
        ax.legend(fontsize=8, frameon=False, loc="upper left")

    fig2.tight_layout()
    err_path = os.path.join(out_dir, "margin_errors.png")
    fig2.savefig(err_path, dpi=dpi, facecolor=SURF)
    plt.close(fig2)
    return main_path, err_path


def plot_latent_geometry(records: list[RunRecord], out_dir: str, *, dpi: int = 150) -> str | None:
    eligible = [(i, r) for i, r in enumerate(records) if r.probe and "geometry" in r.probe]
    if not eligible:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), facecolor=SURF)

    # (a) Explained variance spectrum (log scale)
    _style_ax(axes[0], "(a) Singular Value Spectrum (Explained Variance)", "Singular component rank k", "Explained variance ratio (log)")
    for run_idx, rec in eligible:
        g = rec.probe["geometry"]
        evr = np.asarray(g["explained_variance_ratio"], dtype=np.float64)
        ks = np.arange(1, len(evr) + 1)
        lbl = f"{rec.label} (EffRank={g['effective_rank']:.1f}/{g['z_dim']})"
        axes[0].plot(ks, np.clip(evr, 1e-8, 1.0), color=_color_of(run_idx), lw=2.0, label=lbl)
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=7.8, frameon=False, loc="upper right")

    # (b) Cumulative explained variance
    _style_ax(axes[1], "(b) Cumulative Explained Variance", "Top-k singular components", "Cumulative variance explained")
    axes[1].axhline(0.90, color=REF, lw=1.0, ls="--")
    axes[1].axhline(0.95, color=REF, lw=1.0, ls=":")
    for run_idx, rec in eligible:
        g = rec.probe["geometry"]
        cum = np.asarray(g["cumulative_explained_variance"], dtype=np.float64)
        ks = np.arange(1, len(cum) + 1)
        axes[1].plot(ks, cum, color=_color_of(run_idx), lw=2.0, label=rec.label)
    axes[1].set_ylim(0.0, 1.04)
    axes[1].legend(fontsize=8, frameon=False, loc="lower right")

    # (c) Inter-clip separation vs NN separation vs temporal smoothness
    _style_ax(axes[2], "(c) Inter-Clip Separation vs Temporal Smoothness", "", "Cosine distance (1 - cos)")
    x = np.arange(len(eligible))
    w = 0.20
    metric_bars = [
        ("Inter-clip mean", lambda g: g["pairwise_cosine_dist"]["inter_clip"]["mean"], "#2a78d6"),
        ("Inter-clip NN p50", lambda g: g["pairwise_cosine_dist"]["inter_clip_nn"]["p50"], "#7c4dff"),
        ("Intra-clip mean", lambda g: g["pairwise_cosine_dist"]["intra_clip"]["mean"], "#eda100"),
        ("Temporal dt4 (80ms)", lambda g: g["temporal_smoothness"]["dt4_80ms"]["mean"], "#1baf7a"),
    ]
    for b_idx, (mname, getter, color) in enumerate(metric_bars):
        vals = [float(getter(rec.probe["geometry"])) for _, rec in eligible]
        vals = [v if math.isfinite(v) else 0.0 for v in vals]
        axes[2].bar(x + (b_idx - 1.5) * w, vals, width=w, color=color, edgecolor=SURF, lw=0.7, label=mname)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([r.label for _, r in eligible], rotation=15, ha="right", fontsize=8.5)
    axes[2].legend(fontsize=7.8, frameon=False, loc="upper right")

    fig.tight_layout()
    out_path = os.path.join(out_dir, "latent_geometry.png")
    fig.savefig(out_path, dpi=dpi, facecolor=SURF)
    plt.close(fig)
    return out_path


def plot_dashboard(records: list[RunRecord], out_dir: str, *, dpi: int = 150) -> str | None:
    has_any = any(
        r.probe and any(k in r.probe for k in ("online_eval", "offline_replay", "margin_probe", "geometry"))
        for r in records
    )
    if not has_any:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), facecolor=SURF)

    # Top-left: Online vs Offline 50Hz & 12.5Hz HI return
    ax = axes[0, 0]
    elig_off = [(i, r) for i, r in enumerate(records) if r.probe and ("online_eval" in r.probe or "offline_replay" in r.probe)]
    _style_ax(ax, "(a) Online vs Pure Offline z_ref Return", "", "HI normalized return")
    if elig_off:
        x = np.arange(len(elig_off))
        w = 0.25
        for s_idx, (sname, getter, color) in enumerate(
            [
                ("Online", lambda p: p.get("online_eval"), "#2a78d6"),
                ("Off-50Hz", lambda p: p.get("offline_replay", {}).get("hold_1_50hz"), "#1baf7a"),
                ("Off-12.5Hz", lambda p: p.get("offline_replay", {}).get("hold_4_12p5hz"), "#eb6834"),
            ]
        ):
            vals = [float(getter(r.probe)["norm_return_hi"]) if getter(r.probe) else 0.0 for _, r in elig_off]
            ax.bar(x + (s_idx - 1) * w, vals, width=w, color=color, edgecolor=SURF, lw=0.7, label=sname)
        ax.set_xticks(x)
        ax.set_xticklabels([r.label for _, r in elig_off], rotation=15, ha="right", fontsize=8)
        ax.set_ylim(0.0, 1.08)
        ax.legend(fontsize=8, frameon=False, loc="lower right")
    else:
        ax.text(0.5, 0.5, "No online/offline suite data", ha="center", va="center", color=INK2, transform=ax.transAxes)

    # Top-right: Isotropic Margin Survival
    ax = axes[0, 1]
    elig_mp = [(i, r) for i, r in enumerate(records) if r.probe and "margin_probe" in r.probe]
    _style_ax(ax, "(b) Isotropic Margin Penetration — Survival", "Cosine margin d", "Survival rate (%)")
    if elig_mp:
        ax.axhline(95.0, color=WARN, lw=1.0, ls="--", alpha=0.75)
        for run_idx, rec in elig_mp:
            rows = rec.probe["margin_probe"]["modes"]["isotropic"]
            ax.plot(
                [r["margin_d"] for r in rows],
                [100.0 * r["survival_rate"] for r in rows],
                color=_color_of(run_idx),
                marker=_marker_of(run_idx),
                ms=4.5,
                lw=2.0,
                label=rec.label,
            )
        ax.set_ylim(0, 106)
        ax.legend(fontsize=8, frameon=False, loc="lower left")
    else:
        ax.text(0.5, 0.5, "No margin probe data", ha="center", va="center", color=INK2, transform=ax.transAxes)

    # Bottom-left: Directed Adversarial Margin Survival
    ax = axes[1, 0]
    _style_ax(ax, "(c) Directed Adversarial Margin — Survival", "Cosine margin d", "Survival rate (%)")
    if elig_mp:
        ax.axhline(95.0, color=WARN, lw=1.0, ls="--", alpha=0.75)
        for run_idx, rec in elig_mp:
            rows = rec.probe["margin_probe"]["modes"]["directed"]
            ax.plot(
                [r["margin_d"] for r in rows],
                [100.0 * r["survival_rate"] for r in rows],
                color=_color_of(run_idx),
                marker=_marker_of(run_idx),
                ms=4.5,
                lw=2.0,
                label=rec.label,
            )
        ax.set_ylim(0, 106)
        ax.legend(fontsize=8, frameon=False, loc="lower left")
    else:
        ax.text(0.5, 0.5, "No margin probe data", ha="center", va="center", color=INK2, transform=ax.transAxes)

    # Bottom-right: Singular Value Spectrum + Effective Rank
    ax = axes[1, 1]
    elig_geo = [(i, r) for i, r in enumerate(records) if r.probe and "geometry" in r.probe]
    _style_ax(ax, "(d) Latent Spectrum & Effective Rank", "Singular component rank k", "Explained variance ratio (log)")
    if elig_geo:
        for run_idx, rec in elig_geo:
            g = rec.probe["geometry"]
            evr = np.asarray(g["explained_variance_ratio"], dtype=np.float64)
            ax.plot(
                np.arange(1, len(evr) + 1),
                np.clip(evr, 1e-8, 1.0),
                color=_color_of(run_idx),
                lw=2.0,
                label=f"{rec.label} (ER={g['effective_rank']:.1f}/{g['z_dim']})",
            )
        ax.set_yscale("log")
        ax.legend(fontsize=7.8, frameon=False, loc="upper right")
    else:
        ax.text(0.5, 0.5, "No geometry audit data", ha="center", va="center", color=INK2, transform=ax.transAxes)

    fig.suptitle("SuperMimic FSM-Prior Readiness — Ablation Overview", fontsize=13, fontweight="bold", color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_path = os.path.join(out_dir, "ablation_dashboard.png")
    fig.savefig(out_path, dpi=dpi, facecolor=SURF)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Summarize SuperMimic ablation probe_report.json + train_log.csv files.")
    ap.add_argument(
        "runs",
        nargs="*",
        help="Run directories or probe_report.json paths (optionally prefixed with LABEL=PATH, e.g. A0=results/A0)",
    )
    ap.add_argument("--runs_dir", type=str, default=None, help="Auto-discover run subdirectories inside this folder")
    ap.add_argument("--labels", nargs="*", default=None, help="Optional display labels matching positional runs")
    ap.add_argument("--train_logs", nargs="*", default=None, help="Optional explicit train_log.csv paths matching runs")
    ap.add_argument("--out_dir", "--out", dest="out_dir", type=str, default="results/ablation_summary", help="Output directory for summary & plots")
    ap.add_argument("--x_axis", choices=["iteration", "wall_h", "sim_steps"], default="iteration", help="X-axis for training curves")
    ap.add_argument("--ref_margin", type=float, default=0.08, help="Reference cosine margin d shown in headline summary table")
    ap.add_argument("--dpi", type=int, default=150, help="PNG resolution for saved figures")
    ap.add_argument("--no_plots", action="store_true", help="Skip generating matplotlib plots")
    args = ap.parse_args(argv)

    records = discover_runs(
        args.runs,
        runs_dir=args.runs_dir,
        labels=args.labels,
        train_logs=args.train_logs,
    )
    os.makedirs(args.out_dir, exist_ok=True)

    md_text, summary_rows = build_markdown_summary(records, ref_margin=args.ref_margin)
    print(md_text)

    md_path = os.path.join(args.out_dir, "summary.md")
    with open(md_path, "w") as f:
        f.write(md_text)

    json_path = os.path.join(args.out_dir, "summary.json")
    with open(json_path, "w") as f:
        json.dump(
            {
                "runs": summary_rows,
                "sources": [
                    {
                        "label": r.label,
                        "probe_path": r.probe_path,
                        "train_log_path": r.train_log_path,
                    }
                    for r in records
                ],
            },
            f,
            indent=2,
        )
        f.write("\n")

    written_plots: list[str] = []
    if not args.no_plots:
        p1 = plot_training_curves(records, args.out_dir, x_axis=args.x_axis, dpi=args.dpi)
        p2 = plot_offline_replay(records, args.out_dir, dpi=args.dpi)
        p3, p4 = plot_margin_penetration(records, args.out_dir, dpi=args.dpi)
        p5 = plot_latent_geometry(records, args.out_dir, dpi=args.dpi)
        p6 = plot_dashboard(records, args.out_dir, dpi=args.dpi)
        for p in (p1, p2, p3, p4, p5, p6):
            if p:
                written_plots.append(p)

    print(f"\nSaved Markdown summary: {md_path}")
    print(f"Saved JSON summary:     {json_path}")
    for p in written_plots:
        print(f"Saved plot:             {p}")


if __name__ == "__main__":
    main()
