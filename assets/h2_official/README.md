# 官方 H2 运动学模型

本目录内置的 `H2.urdf` 是整个项目默认使用的标准宇树 H2 模型，保留了宇树官方发布的原始字节和换行符；再分发许可见同目录的 [LICENSE](LICENSE)。

| 来源项 | 固定值 |
| :--- | :--- |
| 官方文件 | [unitreerobotics/unitree_ros · robots/h2_description/H2.urdf](https://github.com/unitreerobotics/unitree_ros/blob/2ded279cfb3207d410b1ade88303e1a8971b0ac3/robots/h2_description/H2.urdf) |
| 官方提交 | [`2ded279cfb3207d410b1ade88303e1a8971b0ac3`](https://github.com/unitreerobotics/unitree_ros/commit/2ded279cfb3207d410b1ade88303e1a8971b0ac3)（2026-11-04） |
| 文件 SHA256 | `ecd8423b947d7b01e3d362876e3e0c66ee9d78e03bc709c504900eee422d2571` |
| 配套官方网格 | [同版本官方 `meshes/` 目录](https://github.com/unitreerobotics/unitree_ros/tree/2ded279cfb3207d410b1ade88303e1a8971b0ac3/robots/h2_description/meshes) |

## 本地离线校验

从项目根目录运行以下命令即可核对文件完整性并打印右臂运动学参数：

```bash
sha256sum assets/h2_official/H2.urdf
python3 scripts/inspect_h2_model.py
```

- 右臂参数与 9 个官方 STL 尺寸快照保存在 [`config/h2_right_arm_kinematics.yaml`](../../config/h2_right_arm_kinematics.yaml)，配图说明见 [`docs/h2_model_and_stl_reference.md`](../../docs/h2_model_and_stl_reference.md)。
- 若以后需要改用其他官方 URDF，直接在阶段 2 标定脚本传入 `--model <你的URDF路径>` 即可（或先用 `scripts/inspect_h2_model.py --urdf <你的URDF路径> --write-config data/processed/arm_model.yaml` 导出配置）。
