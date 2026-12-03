#!/usr/bin/env python3
"""Reproducible parameter search, five ablations, full existing CLI pipeline."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from h2_control.experiment import (
    run_simulation,
    evaluate_pipeline,
    preflight,
    read_waypoints,
)
from h2_control.controller import load_config


def seed_config():
    cfg = load_config()
    cfg.update(
        kp=[260, 240, 150, 180, 90, 70, 45],
        kd=[30, 26, 14, 16, 6, 3.2, 2.4],
        ki=[1560, 1440, 900, 1080, 540, 420, 270],
        approach_min_s=1.0,
    )
    return cfg


def tune(out):
    base = seed_config()
    scores = []
    candidates = [(1.0, 1.0, ratio, 1.0) for ratio in (6, 10, 14, 18)]
    candidates += [
        (duration, gain, ratio, 1.05)
        for duration, gain, ratio in [
            (1.5, 1.0, 8),
            (2.0, 1.0, 8),
            (1.5, 1.15, 8),
            (2.0, 1.15, 8),
            (2.0, 1.15, 6),
        ]
    ]
    for index, (duration, gain, ratio, damping) in enumerate(candidates):
        cfg = dict(base)
        cfg["approach_min_s"] = duration
        cfg["kp"] = (np.asarray(base["kp"]) * gain).tolist()
        cfg["kd"] = (np.asarray(base["kd"]) * np.sqrt(gain) * damping).tolist()
        cfg["ki"] = (np.asarray(cfg["kp"]) * ratio).tolist()
        report = run_simulation(
            out / f"search_{index:02d}",
            controller_config=cfg,
            repeats=2,
            stages=("rp", "ap"),
            progress=False,
        )
        v = [v for v in report["visits"] if v["trial"] > 0]
        worst = max(x["steady_mean_error_mm"] for x in v)
        jitter = max(x["steady_peak_to_peak_mm"] for x in v)
        late = sum(
            x["settling_02mm_s"] is None or x["settling_02mm_s"] > 2.5 for x in v
        )
        score = (
            worst + 2 * jitter + late + 10 * max(0, max(report["peak_fraction"]) - 0.5)
        )
        scores.append(
            dict(
                index=index,
                ki_over_kp=ratio,
                approach_min_s=duration,
                gain_scale=gain,
                damping_scale=damping,
                score=score,
                worst_window_error_mm=worst,
                steady_peak_to_peak_mm=jitter,
                late_visits=late,
                peak_fraction=max(report["peak_fraction"]),
                config=cfg,
            )
        )
        print({k: v for k, v in scores[-1].items() if k != "config"}, flush=True)
    best = min(scores, key=lambda x: x["score"])
    path = ROOT / "config/arm_controller.yaml"
    lines = path.read_text().splitlines()
    for key in ("kp", "kd", "ki", "approach_min_s"):
        lines = [
            f"{key}: {best['config'][key]}  # 可复现九组网格寻优的最终值"
            if s.startswith(key + ":")
            else s
            for s in lines
        ]
    path.write_text("\n".join(lines) + "\n")
    (out / "search.json").write_text(
        json.dumps(dict(candidates=scores, selected=best), indent=2) + "\n"
    )
    return scores


def benchmark(out, robustness=True, only=None):
    cfg = load_config()
    rows = []
    variants = [
        ("iter0", "pd_baseline", False),
        ("iter1", "pd_tuned", False),
        ("iter2", "pd_gravity", False),
        ("iter3", "adaptive_precision", False),
        ("iter4", "adaptive_precision", True),
    ]
    for name, mode, approach in variants:
        if only and name not in only:
            continue
        c = dict(cfg) if name == "iter4" else seed_config()
        folder = out / name
        run_simulation(folder, mode, controller_config=c, consistent=approach)
        s = evaluate_pipeline(folder)
        rows.append(
            dict(iteration=name, controller=mode, consistent_approach=approach, **s)
        )
        (out / "iterations.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
        )
        print(
            name,
            {k: v for k, v in s.items() if k not in ("rp", "ap", "ad")},
            flush=True,
        )
    if robustness:
        scenarios = [
            ("hz50", dict(control_hz=50, command_delay_s=0.004, seed=20261217)),
            ("hz200", dict(control_hz=200, command_delay_s=0.002, seed=20261225)),
            (
                "payload_minus20",
                dict(
                    control_hz=100,
                    hand_mass_scale=0.8,
                    hand_inertia_scale=0.8,
                    seed=20261301,
                ),
            ),
            ("friction_plus30", dict(control_hz=100, seed=20261302)),
        ]
        results = []
        base = yaml.safe_load((ROOT / "config/sim_realistic.yaml").read_text())
        for name, change in scenarios:
            physics = dict(base)
            physics.update(change)
            if name == "friction_plus30":
                for key in ("coulomb_static", "coulomb_dynamic"):
                    physics[key] = (np.asarray(physics[key]) * 1.3).tolist()
            report = run_simulation(
                out / name,
                physics=physics,
                repeats=3,
                stages=("rp", "ap"),
                progress=False,
            )
            v = [x for x in report["visits"] if x["trial"] > 0]
            results.append(
                dict(
                    scenario=name,
                    seed=physics["seed"],
                    control_hz=physics["control_hz"],
                    maximum_window_error_mm=max(x["steady_mean_error_mm"] for x in v),
                    maximum_window_peak_to_peak_mm=max(
                        x["steady_peak_to_peak_mm"] for x in v
                    ),
                    late_visits=sum(
                        x["settling_02mm_s"] is None or x["settling_02mm_s"] > 2.5
                        for x in v
                    ),
                    peak_torque_percent=max(report["peak_fraction"]) * 100,
                    visits=len(v),
                )
            )
            print(results[-1], flush=True)
        (out / "robustness.json").write_text(json.dumps(results, indent=2) + "\n")
    collect(out)
    return rows


def collect(out):
    rows = []
    for i in range(5):
        folder = out / f"iter{i}"
        if (folder / "summary.json").exists():
            report = json.loads((folder / "run.json").read_text())
            rows.append(
                dict(
                    iteration=f"iter{i}",
                    controller=report["controller"],
                    consistent_approach=report["consistent_approach"],
                    **json.loads((folder / "summary.json").read_text()),
                )
            )
    (out / "iterations.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
    )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "data/results/benchmark")
    p.add_argument("--tune", action="store_true")
    p.add_argument("--search-only", action="store_true")
    p.add_argument("--skip-preflight", action="store_true")
    p.add_argument("--skip-robustness", action="store_true")
    p.add_argument("--only", nargs="+", choices=[f"iter{i}" for i in range(5)])
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.skip_preflight:
        result = preflight(read_waypoints(), load_config())
        (a.out / "preflight.json").write_text(json.dumps(result, indent=2) + "\n")
        print(result, flush=True)
    if a.tune or a.search_only:
        tune(a.out)
    if not a.search_only:
        benchmark(a.out, not a.skip_robustness, a.only)


if __name__ == "__main__":
    main()
