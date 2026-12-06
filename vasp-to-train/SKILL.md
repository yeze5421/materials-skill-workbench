---
name: vasp-to-train
description: 将 VASP 静态自洽计算转换为 NEP、MACE 共用的 train.xyz。自动读取 POSCAR 的元素、顺序和原子数，与 OUTCAR 或 vasprun.xml 的赝势、结构及收敛信息核对；适用于单个计算目录、批量目录和复制到服务器使用的转换脚本。不用于运行训练或提取分子动力学轨迹。
---

# VASP 转 NEP / MACE 训练集

使用 [scripts/vasp_to_train.py](scripts/vasp_to_train.py) 完成转换。脚本只依赖 Python 标准库，不需要安装 NumPy、ASE 或 MACE，也不硬编码材料、元素、原子数、服务器路径或目录数量。

## 使用流程

1. 查看用户指定目录，判断是一个计算目录，还是包含多个计算目录的父目录。只检查相关输入，不修改 VASP 原文件。
2. 每个计算必须有带明确元素行的 VASP 5/6 `POSCAR`，以及对应的 `OUTCAR`；仅在没有 OUTCAR 时尝试 `vasprun.xml`，此时还需要 `OSZICAR` 验证电子收敛。POSCAR 单独不能提供能量和力。
3. 调用脚本，读取输出摘要与 CSV。成功时报告实际帧数、元素/原子数及输出路径；失败时指出具体目录和原因，不将部分完成描述为全部成功。

```bash
python "<SKILL_DIR>/scripts/vasp_to_train.py" --root "<计算目录或批量父目录>"
```

`<SKILL_DIR>` 替换为当前 skill 的实际绝对路径。输出默认保存在 `--root` 指定目录内，不能误写进 skill 安装目录。脚本同时支持 Windows 和 Linux。

用户在服务器使用时，交付这个独立的 `.py` 文件及最短命令即可；用户可将它复制到任何计算父目录，再运行：

```bash
python3 vasp_to_train.py
```

如果服务器不在当前可访问环境中，只交付脚本和命令，不能声称已经检查或转换服务器数据。

## 目录识别与选项

- 默认支持根目录自身的一次计算，或直属子目录中的多次计算；批量目录不必命名为六位数字，按路径中的数字自然排序，例如 2 在 10 前面。
- 嵌套多层时使用 `--recursive`。不跟随目录符号链接；不要无请求扫描整个磁盘。编号目录即使没有结果也会进入检查，避免悄悄遗漏未完成计算。
- `--check-only`：只验证并生成 CSV，不生成或替换 XYZ。
- `-o other.xyz`：指定输出；相对路径以 `--root` 为基准。
- `--energy sigma0`：明确要求时改用 `energy(sigma->0)`。默认使用 TOTEN（free energy）；train、valid、test 的能量定义必须一致，生成 test 不是改用 sigma0 的理由。
- `--allow-partial`：只有用户明确接受不完整集合时使用。仅写入通过检查的构型，并返回非零退出码 2，提醒仍有失败目录。

## 必须保留的检查

从 POSCAR 展开每个原子的元素和顺序，但必须与该次计算输出中的实际元素/赝势、原子数、晶胞和坐标一致。同目录存在 POTCAR 时也检查它。遇到 Ga/O 与 Pb/Te 等冲突时停止发布结果；不能仅更改 XYZ 元素名，不能根据任务名称猜测实际元素，也不能自动取其他目录的 POTCAR 来消除冲突。旧版 POSCAR 没有明确元素行时应说明输入缺失，不能猜测。

每个目录只接受一个完成且电子收敛的静态自洽构型；不把多步弛豫、分子动力学、未完成输出或非自洽结果混入训练集。Selective Dynamics 的固定标记不应导致原始 DFT 力被人为清零。检查失败时按 CSV 定位问题，不擅自降低检查标准。

全部有效构型写入一个 train.xyz，默认不切分 train/valid/test。默认只要有目录失败，就不发布新的 XYZ，已有文件保留。成功替换已有 XYZ 或 CSV 前，脚本先生成带时间戳的 `.bak_...` 副本，并以临时文件原子替换。

## 输出契约

输出为 extended XYZ，每个计算目录一帧：

| 字段 | 内容 |
| --- | --- |
| `Lattice`、`pos`、`species` | 晶胞和坐标（Å），核验过的逐原子元素 |
| `energy`、`REF_energy` | 相同的总能量（eV），分别方便 NEP 和 MACE 读取 |
| `force` | 原子力（eV/Å），`Properties=species:S:1:pos:R:3:force:R:3` |
| `virial` | 有应力时写入，整体构型的 virial（eV） |
| `REF_stress` | 有应力时写入，拉伸为正的应力（eV/Å³） |
| `source_dir`、`source_path` | 稳定来源 ID、相对于根目录的原始计算目录 |
| `energy_kind`、`identity_check` | 能量口径、元素核验标记 |

`virial = -volume * REF_stress`。只在原始输出存在应力时写入应力/virial，不能补零假装存在标签。

同时生成 `train.conversion.csv`，记录每个目录的通过/失败状态、源文件、元素计数、能量及错误原因。自定义 XYZ 名称时，CSV 使用同名主干。

MACE 读取该文件时指定 `--energy_key=REF_energy --forces_key=force`；如果确实使用应力标签，再加 `--stress_key=REF_stress`。这是读取字段名称，不是另一个转换步骤。不要因本 skill 自动生成训练配置、提交任务或划分数据集。
