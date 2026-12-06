---
name: mlip-phonon
description: 用已训练的 MACE 势对同一组 Phonopy 有限位移超胞计算力，与 DFT 比较谐声子色散、频率误差和虚频比例。适用于晶格动力学和声子谱验证。
---

# 机器学习势声子谱

工作台选择“声子谱与 DFT 对照”。在任务目录保存 `phonon.yaml`，从[配置示例](phonon.example.yaml)改参考和权重路径。使用“核对声子参考数据和模型”预检，再用“计算并比较声子谱”提交。命令行调用 `scripts/run_phonon.py --config phonon.yaml --check` 或 `--execute`，选择工作台使用的 WSL 科研 Python。

- 输入来自同一晶体的 Phonopy 参考文件，核查晶相、原胞、超胞、位移和力单位。记录参考计算的泛函、来源和原始文件。多模型共用参考几何，测试时不分别用每个势松弛。
- 模型条目填写真实权重和唯一 ID；`trusted: true` 仅用于已确认来源的 MACE 权重。共享 GPU 串行计算各势，在同一有限位移协议下重建二阶力常数。运行环境使用 phonopy、seekpath、ASE、MACE、PyTorch、NumPy 和 Matplotlib。本机已验证的 Phonopy 为 3.4.0。
- 极性晶体的 `nac: reference` 从 DFT 参考读 Born 有效电荷与介电张量，给所有势和参考施加相同非解析修正。在论文标明电学响应来自 DFT。评估纯短程模型时显式设置 `nac: 'off'`。
- 主指标取统一 q 网格的频率误差。运行前定好低频窗口、虚频容差和 q 网格。高对称路径用于绘图。近简并和交叉处，逐 q 排序的频率比较只能解释为频谱误差。核实每个势的完整位移覆盖，再报告排名；单个微调种子的结果只代表这组权重。

结果目录写出全频及低频色散图、phonon_metrics.csv、mesh_frequencies.csv 和 band_frequencies.csv。manifest.json 记录输入与程序哈希、软件版本、有限位移力的处理方法和采样口径。
