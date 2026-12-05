#!/usr/bin/env python3
from tools.analysis_cli import metadata, parser, run, samples, save_metadata
from h2_accuracy.repeatability import save_repeatability


def main():
    p = parser("阶段 1：世界系四球刚体原点的重复定位精度（默认 3×20）。")
    p.add_argument("--repeats", default=20, type=int, help="每点预期访问次数（默认 20）")
    args = p.parse_args()
    visits = samples(args, "rp")
    record = metadata(args, "rp", visits)
    summary = save_repeatability(visits, args.out, repeats=args.repeats)
    save_metadata(record, args.out)
    for row in summary:
        print(f"{row['point_id']}  RP = {row['rp_mm']:.4f} mm")
    print(args.out / "rp_summary.csv")


if __name__ == "__main__":
    run(main)
