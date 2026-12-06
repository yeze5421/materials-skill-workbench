---
name: vasp-gpu-batch
description: 在 WSL Linux 环境 的本地计算工作台用单张 NVIDIA GPU 按结构清单逐帧跑 VASP 静态自洽计算，支持输入核对、中断续跑和汇总带能量、力、应力的测试集。
---

# VASP 单卡逐帧静态标注

在工作台中打开含 `INPUT` 的任务目录，选择 **VASP 单卡批量单点**。用 **核对结构清单与 VASP 输入** 做预检。用 **开始或继续逐帧计算** 开始或接续同一批。工作台以任务目录为当前目录，在 WSL Linux 环境 调用 [run_batch.py](scripts/run_batch.py)。

## 输入与帧范围

`INPUT` 是 UTF-8 JSON。以下配置用于 3C-SiC 的五来源测试集。用于其他批次时，设置该批的清单、预期帧数、模板目录与结果目录。

```json
{
  "skill": "vasp-gpu-batch",
  "manifest": "frames.csv",
  "expected_frames": 100,
  "template_dir": "VASP模板",
  "output_dir": "DFT结果",
  "launcher": "/absolute/path/to/run_vasp_gpu.sh"
}
```

`frames.csv` 每行对应一个结构。字段为原始编号 `frame_id`（保留前导零）、来源 `method`、相对任务目录的 `poscar`、原文件的 `sha256`。执行范围和最终帧序由清单确定。正式组与留出的对照组分别维护清单。重新分组时，按原始来源标签分配，并核对编号与哈希的并集、交集。

`template_dir` 存放该材料静态标注用的 `INCAR`、`KPOINTS`、`POTCAR`。引用同材料训练标签已用的设置，核对元素顺序、赝势版本、截断能、k 点、电子收敛条件与应力设置。结构保持固定晶胞和坐标。将示例中的 `launcher` 改为本机 Bash 启动脚本的路径。该脚本在帧目录内加载本机 VASP 的 MPI/CUDA 环境，调用单卡 `vasp_std` 并返回其退出码。

## 核对、运行和续跑

在 WSL 的任务目录也可直接调用：

```bash
python3 /absolute/path/to/materials-skill-workbench/vasp-gpu-batch/scripts/run_batch.py check
python3 /absolute/path/to/materials-skill-workbench/vasp-gpu-batch/scripts/run_batch.py run
```

第一个命令核对整张清单和输入。第二个命令开始正式计算，每次处理一个结构。同一 WSL 用户通过本 skill 提交多个批次时，后提交的任务可在日志中查看是否正在等待 GPU 0。已取得显卡的批次退出后，等待的任务自动继续。用同一份配置、输入和输出目录再次运行可续算。未收敛或标签不完整的帧可从对应编号的日志查找原因。修改参考计算设置时，为新协议使用独立结果目录。

所有帧都通过核验后，在 `output_dir/test.extxyz` 按清单顺序汇总。通过同一软件库内的 `vasp-to-train` 核对电子收敛、晶胞、原子身份、逐原子力和应力。能量取 OUTCAR 中的 TOTEN（eV），原子力单位为 eV/Å，拉伸为正的应力单位为 eV/Å³。保留来源与原始编号，便于按五组分别评估误差。
