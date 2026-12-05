"""重复到位统计。内部坐标为 m，CSV 中的长度单位标在列名中。"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def rp_statistics(positions_m):
    p = np.asarray(positions_m, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError("RP requires at least two finite XYZ samples")
    center = p.mean(axis=0)
    radius_mm = np.linalg.norm(p - center, axis=1) * 1000
    mean_radius = radius_mm.mean()
    std = radius_mm.std(ddof=1)
    stats = dict(n=len(p), mean_radius_mm=mean_radius, std_radius_mm=std,
                 rp_mm=mean_radius + 3 * std)
    for i, axis in enumerate("xyz"):
        stats[f"center_{axis}_m"] = center[i]
        stats[f"range_{axis}_mm"] = np.ptp(p[:, i]) * 1000
    if len(p) == 20:
        drift = (p[10:].mean(axis=0) - p[:10].mean(axis=0)) * 1000
        for axis, value in zip("xyz", drift):
            stats[f"drift_{axis}_mm"] = value
        stats["drift_norm_mm"] = np.linalg.norm(drift)
    return stats


def group_trials(visits, stage, *, repeats=20):
    if type(repeats) is not int or repeats < 2:
        raise ValueError("repeats must be an integer >= 2")
    groups = {}
    for visit in visits:
        if visit.stage == stage:
            groups.setdefault(visit.point_id, []).append(visit)
    if len(groups) != 3:
        raise ValueError(f"{stage}: expected exactly 3 points, found {len(groups)}")
    for name, group in groups.items():
        group.sort(key=lambda v: v.trial)
        if [v.trial for v in group] != list(range(1, repeats + 1)):
            raise ValueError(f"{stage}/{name}: need one valid arrival per trial 1..{repeats}")
    return groups


def write_table(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_axes(rows, field, ylabel, path):
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True, constrained_layout=True)
    for ax, axis in zip(axes, "xyz"):
        for name in dict.fromkeys(row["point_id"] for row in rows):
            group = [row for row in rows if row["point_id"] == name]
            ax.plot([r["trial"] for r in group], [r[field.format(axis)] for r in group],
                    marker=".", label=name)
        ax.axhline(0, color="gray", linewidth=0.7)
        ax.set_ylabel(f"{axis.upper()} {ylabel} (mm)")
        ax.grid(alpha=0.25)
    axes[0].legend()
    axes[-1].set(xlabel="Arrival", xticks=sorted({row['trial'] for row in rows}))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate_repeatability(visits, *, repeats=20):
    summary, rows = [], []
    for name, group in group_trials(visits, "rp", repeats=repeats).items():
        p = np.array([v.position for v in group])
        summary.append({"point_id": name, **rp_statistics(p)})
        for v, delta in zip(group, (p - p.mean(axis=0)) * 1000):
            row = dict(point_id=name, trial=v.trial, n_frames=v.n_frames)
            for axis, pos, dev in zip("xyz", v.position, delta):
                row[f"rb_world_{axis}_m"] = pos
                row[f"deviation_{axis}_mm"] = dev
            rows.append(row)
    return summary, rows


def save_repeatability(visits, out, *, repeats=20):
    summary, rows = evaluate_repeatability(visits, repeats=repeats)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_table(out / "rp_summary.csv", summary)
    write_table(out / "rp_visits.csv", rows)
    plot_axes(rows, "deviation_{}_mm", "from group center", out / "rp_deviations.png")
    return summary
