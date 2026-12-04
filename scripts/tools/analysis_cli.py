"""各阶段入口共用的采样参数。"""
import argparse
from hashlib import sha256
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from h2_accuracy.io_utils import (
    MAX_SETTLE_S, MAX_WINDOW_S, MIN_SETTLE_S, extract_visits, sampling_window, validate_sampling_window,
)


def run(main):
    """Expected input errors are concise; programming errors retain their traceback."""
    try:
        main()
    except (ValueError, OSError, yaml.YAMLError, ET.ParseError) as exc:
        raise SystemExit(f"错误：{exc}") from None


def file_record(path):
    path = Path(path).resolve()
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "sha256": digest.hexdigest()}


def metadata(args, stage, visits):
    inputs = {name: file_record(getattr(args, name)) for name in
              ("mocap", "events", "joints", "model", "offset", "waypoints", "calibration")
              if getattr(args, name, None) is not None}
    filenames = {
        "rp": ["rp_summary.csv", "rp_visits.csv", "rp_deviations.png"],
        "calib": ["world_to_torso_calib.yaml", "calib_residuals.csv"],
        "ap": ["ap_summary.csv", "ap_visits.csv", "ap_distances.csv", "ap_errors.png"],
    }[stage] + ["run_metadata.yaml"]
    outputs = {(args.out / name).resolve() for name in filenames}
    if outputs & {Path(record["path"]) for record in inputs.values()}:
        raise ValueError("结果文件会覆盖输入文件，请另选 --out 目录")
    return dict(schema_version=1, stage=stage, inputs=inputs,
                rigid_body=visits[0].rigid_body, requested_rigid_body=args.rigid_body,
                settle_s=args.settle_s, window_s=args.window_s,
                window_convention="[arrival + settle_s, arrival + settle_s + window_s)",
                n_visits=len(visits), n_frames=[v.n_frames for v in visits])


def save_metadata(value, out):
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_metadata.yaml").write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def parser(description):
    settle, window = sampling_window()
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--mocap", required=True, type=Path, help="动捕帧 CSV")
    p.add_argument("--events", required=True, type=Path, help="到位事件 CSV")
    p.add_argument("--out", type=Path, required=True, help="分析结果目录")
    p.add_argument("--rigid-body", help="Motive 刚体名称")
    p.add_argument("--settle-s", default=settle, type=float,
                   help=f"等待时间 [{MIN_SETTLE_S:.1f}, {MAX_SETTLE_S:.1f}] s（默认 {settle:.1f}）")
    p.add_argument("--window-s", default=window, type=float,
                   help=f"统计窗口 (0, {MAX_WINDOW_S:.1f}] s（默认 {window:.1f}）")
    return p


def samples(args, stage):
    validate_sampling_window(args.settle_s, args.window_s)
    return extract_visits(args.mocap, args.events, getattr(args, "joints", None),
                          rigid_body=args.rigid_body, settle_s=args.settle_s,
                          window_s=args.window_s, stage=stage)
