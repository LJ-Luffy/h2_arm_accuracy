# 固定版本 Wuji Hand 2.2 资产

- 官方包：`wuji-hand2-2-description==2026.11.26`（MIT，见 LICENSE）。
- `source/right.urdf` 和 `source/right.xml` 是经 SHA256 校验的原文快照，仅作审计/离线构建输入；其原有相对 mesh 路径不在 `source/` 下解析。
- `source_manifest.json` 记录 wheel、发布版本、包内摘要和提取文件 SHA256。
- `external_assets.json` 固定 H2 网格与官方机械 PDF 的 URL/SHA256。
- `mesh_bounds.json` 记录官方 STL 的局部 AABB，单位 m；用作无需网格的接触代理，不能代替质量/惯量。
- `cache/` 与 `vendor/` 不入库。运行 `python3 scripts/fetch_wuji_hand2.py --extras` 后，可直接加载 `vendor/urdf/right.urdf` 或 `vendor/mjcf/right.xml`。

集成步骤、模型边界、安装参数与验证数据见 [完整指南](../../docs/wuji_hand2_integration.md)。
