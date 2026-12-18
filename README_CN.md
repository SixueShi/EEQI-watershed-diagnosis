# EEQI R16.4 最终公开版

科学结果与论文最终分析（v1.1.0）一致。包含完整的子流域尺度计算代码、数据、空间关系、模型和统计结果，Appendix E 敏感性分析，以及 Fig. 3、4b、5–8、S2 的制图代码和获准公开的输入。R16.4 完善 Fig. 4b 图例，恢复 Fig. 8 的原论文三维分离制图方案，不改变科学数据、计算代码、已存档模型和参考结果。

按作者授权：原始土地利用和生态保护红线图层、Fig. 4a 和 4c 绘图代码、Fig. 8 的原始显示分区 GPKG 不公开。Fig. 4 相关统计计算与数值表仍保留；Fig. 4b 使用已有的公开子流域、河流、EEQI 和水系归属绘制，不需要新的空间图层；Fig. 8 默认使用获准公开的190个显示单元精简 SHP 及归属 CSV，按原论文三维分离视角制图。四个功能区的高度仅表示平均 EEQI 排序，不表示真实高程，也不是按 EEQI 数值比例缩放。可通过 --fig8-display 187 或 --fig8-display 190 显式选择二维辅助版本。所有归因分析及统计均以187个 HydroID 为单位。ECR 分类 CSV 与 CHEQ/EQI 子流域统计数据可公开。不分发论文成图或地图 PNG 缓存。Fig. 1、2、S1 不纳入制图。

按 docs/INSTALL.md 安装依赖后，在包根目录运行：
```bash
python -B run_all.py verify
python -B verify_archived_module.py
python -B run_all.py reproduce --out ../EEQI_recomputed
python -B run_all.py sensitivity --out ../EEQI_sensitivity_recomputed
python -B run_all.py figures --out ../EEQI_figures --render-all
```
仅绘制含完整图例的 Fig. 4b 可运行 `python -B run_all.py figures --out ../EEQI_fig4b --render 4`，或直接执行 `python -B figures/code/draw_fig4b.py --out ../EEQI_fig4b_standalone`。`--render-all` 自动包含 Fig. 4b。无 GIS 依赖时，可运行 `python -B run_all.py figures --out ../EEQI_plot_QA --render 3 7 --render-s2`。独立重算不覆盖最终科学结果。附表采用最后编号 S9–S13。详见 DATA_LICENSE.md、docs/INTEGRATION_QA.md 和 docs/DATA.md。

## 本地复现核查

2026-12-18 本地 Windows 环境中，直接加载归档模块模型计算 187 × 21 SHAP 矩阵：最大绝对差异约 1.29e-8，低于 1e-6 容差。48 张制图源表与正式参考值一致，R16.1 的六幅公开图件成功绘制。R16.2 将 Fig. 8 改为二维公开制图版本，其统计数据不变。
独立重新训练的模块模型 R² 为 0.986237475，归档值为 0.984096008；19 个子流域的主导约束分类改变。总体归因排序和主要约束类别一致，但不能视为逐项完全复现，差异原因尚未证实。正式模型及科研结果始终以 R16/R14S2 锁定参考为准，独立重算结果不覆盖参考值。详见 docs/LOCAL_REPRODUCTION.md。
