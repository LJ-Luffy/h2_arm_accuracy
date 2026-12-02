"""各阶段入口共用的采样参数。"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from h2_accuracy.io_utils import extract_visits


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--mocap", required=True, type=Path, help="动捕帧 CSV")
    p.add_argument("--events", required=True, type=Path, help="到位事件 CSV")
    p.add_argument("--out", type=Path, required=True, help="分析结果目录")
    p.add_argument("--rigid-body", help="Motive 刚体名称")
    p.add_argument("--settle-s", default=2.5, type=float, help="等待时间 s，2 到 3（默认 2.5）")
    p.add_argument("--window-s", default=1.0, type=float, choices=[1.0], help="统计窗口 s")
    return p


def samples(args, stage):
    if not 2.0 <= args.settle_s <= 3.0:
        raise ValueError("--settle-s must be in [2, 3]")
    return extract_visits(args.mocap, args.events, getattr(args, "joints", None),
                          rigid_body=args.rigid_body, settle_s=args.settle_s,
                          window_s=args.window_s, stage=stage)
