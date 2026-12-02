#!/usr/bin/env python3
from _analysis_cli import parser, samples
from h2_accuracy.repeatability import save_repeatability


def main():
    args = parser("阶段 1：世界系四球刚体原点的重复定位精度（3×20）。").parse_args()
    summary = save_repeatability(samples(args, "rp"), args.out)
    for row in summary:
        print(f"{row['point_id']}  RP = {row['rp_mm']:.4f} mm")
    print(args.out / "rp_summary.csv")


if __name__ == "__main__":
    main()
