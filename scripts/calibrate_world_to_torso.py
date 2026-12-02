#!/usr/bin/env python3
from pathlib import Path

from _analysis_cli import parser, samples
from h2_accuracy.calibration import calibrate, save_calibration
from h2_accuracy.kinematics import ArmModel, DEFAULT_URDF, read_offset


def main():
    p = parser("阶段 2：用 15–18 个姿态拟合世界系与胸部系的双向刚体变换。")
    p.add_argument("--joints", required=True, type=Path, help="实测右臂 q(rad) 日志")
    p.add_argument("--model", type=Path, default=DEFAULT_URDF)
    p.add_argument("--offset", required=True, type=Path)
    p.add_argument("--orientation-weight", type=float, default=0.0, help="精修姿态权重 m/rad；0 为仅位置拟合")
    args = p.parse_args()
    model = ArmModel(args.model)
    tcp_link, offset = read_offset(args.offset, model)
    result = calibrate(samples(args, "calib"), model, tcp_link,
                       offset, args.orientation_weight)
    result.update(model_source=str(args.model), rigid_body=args.rigid_body,
                  settle_s=args.settle_s, window_s=args.window_s)
    save_calibration(result, args.out)
    print(f"RMSE {result['rmse_mm']:.4f} mm, max {result['max_error_mm']:.4f} mm, "
          f"LOOCV RMSE {result['loocv_rmse_mm']:.4f} mm")
    print(args.out / "world_to_torso_calib.yaml")


if __name__ == "__main__":
    main()
