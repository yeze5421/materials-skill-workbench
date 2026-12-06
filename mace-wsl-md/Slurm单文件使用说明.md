# MACE 材料模拟：Slurm 单文件入口

## 固定提交命令

把 `submit_mace_sim.slurm` 上传到任意一个实验目录，在那个目录执行：

```bash
sbatch -p GPU submit_mace_sim.slurm
```

以后更换材料、模型、温度或模拟步数，都修改该实验目录的 `config.json`，提交命令保持不变。
`GPU` 是原集群的分区名；更换集群时按实际名称设置。

提交文件已内置模拟程序，不需要上传整个 `mace-wsl-md` 目录。
服务器仍需要安装 Python 3.10+、MACE、PyTorch、ASE 等运行环境，并能访问所需模型。
本入口执行材料模拟，计算能量和力、优化原子位置或运行分子动力学。

## 一个作业目录准备什么

```text
任意实验目录/
├── submit_mace_sim.slurm     固定提交文件
├── config.json              本次模拟的配置
├── POSCAR                   本次材料的原子结构，可换成其他格式/文件名
└── model.model              使用本地模型时准备，也可在配置中指向服务器其他路径
```

结构支持 ASE 可读取的 POSCAR、CIF、extxyz、traj 等格式。
结构路径和模型路径写在 `config.json` 内。配置中的相对路径始终相对于这个配置文件所在目录。
输入结构应已具备正确晶胞、边界条件和原子位置；程序不会自动建立真空层或扭转界面。

## 第一次创建配置

如果只有提交文件，可在作业目录执行：

```bash
bash submit_mace_sim.slurm --init
```

它只生成 `config.json`，不运行计算，也不覆盖已有配置。
也可以将包内的 `config.example.json` 复制成 `config.json`。
接着修改配置、准备对应结构，再预检并提交：

```bash
bash submit_mace_sim.slurm --check
sbatch -p GPU submit_mace_sim.slurm
```

`--check` 读取配置和结构，不加载模型、不做能量计算、不创建计算输出目录。
预检仍需要 ASE 和 NumPy。通过预检并不表示已经验证模型精度或 GPU 兼容性。

## 配置中通常改什么

### 结构文件

```json
"structure": {
  "file": "POSCAR",
  "repeat": [1, 1, 1],
  "pbc": null
}
```

- `file`：更换成自己的结构文件名。
- `repeat`：按三个晶格方向复制已有结构，例如 `[2,2,2]`；这不生成扭转结构。
- `pbc: null`：保留结构文件里的周期性。
- 二维薄层若要明确设置边界，可使用 `"pbc": [true,true,false]`。

### 选择模型

默认模板选择官方原版 MACE-MP-0 small：

```json
"model": {
  "family": "mp",
  "name": "small",
  "path": null,
  "dtype": "float32",
  "trusted": true,
  "dispersion": false,
  "enable_cueq": false
}
```

如果模型尚未缓存，MACE 可能尝试下载。服务器不能联网时，请改用已经准备好的本地模型。

使用你自己训练好、来源可信的模型时，改为：

```json
"model": {
  "family": "local",
  "name": null,
  "path": "model.model",
  "dtype": "float32",
  "trusted": true,
  "dispersion": false,
  "enable_cueq": false
}
```

`path` 可以写相对路径，也可指向服务器上共享模型的绝对路径。
只有确认来源可信的 checkpoint 才将 `trusted` 设为 `true`。模型必须支持结构中的元素，并提供能量与力。
本地模型文件会记录校验值，不会复制进每次运行的结果目录；复核或续跑时应保留原模型。

### 模拟类型和参数

```json
"run": {
  "mode": "md",
  "steps": 1000,
  "temperature_K": 300,
  "timestep_fs": 1,
  "friction_per_fs": 0.002,
  "seed": 2026,
  "log_interval": 10,
  "trajectory_interval": 20,
  "fix_com": true,
  "restart": null
}
```

| 配置 | 含义 |
| --- | --- |
| `mode: "md"` | 固定晶胞 Langevin 恒温分子动力学 |
| `steps` | MD 的步数；续跑时表示额外步数 |
| `temperature_K` | 目标温度，单位 K |
| `timestep_fs` | 时间步长，单位 fs，应按材料和温度验证 |
| `log_interval` | 每隔多少步记录日志 |
| `trajectory_interval` | 每隔多少步保存轨迹和检查点 |
| `mode: "single_point"` | 单点能量和力计算，不推进 MD |
| `mode: "relax"` | 固定晶胞，使用 FIRE 优化原子坐标 |

结构优化可在 `run` 中增加：

```json
"fmax_eV_A": 0.05,
"relax_max_steps": 200
```

这些 JSON 片段用于修改完整 `config.json` 中对应的部分，不能逐段直接拼成一个 JSON 文件。
可使用的完整起始模板是 `config.example.json`。
当前支持固定晶胞计算，不实现恒压 NPT 或晶胞优化。

## 资源设置

默认资源：一个节点、一个任务、2 个 CPU、1 张 GPU、最长 12 小时。
没有绑定具体节点或分区，由提交命令指定分区，由 Slurm 选择节点。

如需调整资源，仍然用同一个入口：

```bash
sbatch -p GPU -c 8 -t 24:00:00 --mem=32G submit_mace_sim.slurm
```

| 参数 | 含义 |
| --- | --- |
| `-p GPU` | 选择 GPU 分区，名称按集群实际情况填写 |
| `-c 8` | 申请8个 Slurm CPU 执行单元，程序线程数会同步为8 |
| `-t 24:00:00` | 最长运行24小时，受集群规则限制 |
| `--mem=32G` | 申请32GB主机内存，GPU显存由显卡决定 |
| `-w hydrogen03` | 可选，要求在此节点运行；默认不指定 |

资源选项必须放在脚本名前。
Slurm 下线程数以实际分配的 `SLURM_CPUS_PER_TASK` 为准，会覆盖 JSON 的 `runtime.threads`。
当前入口只支持单节点、单任务、单张可见 CUDA GPU；增加GPU申请数不会自动变成多卡计算。
保持 Slurm 分配的 `CUDA_VISIBLE_DEVICES`，不要在集群脚本中手动换成物理卡编号。

未指定自定义 GPU 锁时，Slurm 使用节点和作业专属的本地锁，避免多个不同节点的作业相互阻挡。
配置里显式指定的 `runtime.gpu_lock_file` 仍会保留，适合确有共享锁需求的场景。

## Python 环境

Python 的选择顺序是：

1. `MACE_PYTHON` 环境变量。
2. `PYTHON_BIN` 环境变量。
3. 已激活的 Conda 环境。
4. 其余情况使用 `PATH` 中的 `python3`。

如需指定 MACE 解释器，可在提交前设置环境变量。

```bash
export MACE_PYTHON=/path/to/mace/environment/bin/python
sbatch -p GPU submit_mace_sim.slurm
```

Slurm 需要将环境变量传入作业，例如保留默认 `--export=ALL`。
代码不会安装软件或修改已有环境。D3、CuEq 等可选功能只有在配置启用且对应依赖存在时才使用。

## 结果在哪里

默认每次创建新的 `runs/时间_任务名_随机标识/` 目录，原结果不会被覆盖。
`runs/latest` 指向最近启动的任务；并行运行时，请使用 Slurm 输出中打印的完整目录定位各自结果。

| 输出 | 用途 |
| --- | --- |
| `MACE_SIM_作业号.out/.err` | Slurm 控制台日志，打印实际输出路径和返回码 |
| `run.log` | 详细计算日志 |
| `trajectory.traj` | 原子运动或优化轨迹，含能量、力和动量 |
| `checkpoint.traj` | 最近保存的检查点 |
| `final.extxyz` / `final.vasp` | 最终结构；满秩晶胞时写出 VASP 文件 |
| `summary.json` | 最终状态、能量、步数等结果 |
| `status.json` | 状态与退出码 |
| `config.resolved.json` | 实际配置，包括 Slurm 分配的 CPU 线程数 |
| `source/` | 原始配置和输入结构快照 |
| `run_mace.snapshot.py`、`slurm_entry.snapshot.py` | 本次运行程序的持久快照 |
| `provenance.json` | 输入和程序哈希、模型指纹、软件版本及作业信息 |

查看最新计算日志：

```bash
tail -f runs/latest/run.log
```

退出日志监视不会停止 Slurm 中的计算。
任务在前台等待计算完成，实际成功/失败退出码会返回给 Slurm。弛豫达到步数上限仍未收敛时，返回 `not_converged` 和非零退出码。

收到普通 SIGTERM/SIGINT 时入口会转发给计算进程并等待退出，worker 尽可能记录失败摘要，保留最近已写出的检查点。
强制 SIGKILL、节点断电或文件系统故障无法保证更新最终状态。

## 续跑

在 `config.json` 的 `run.restart` 写入本工具产生的 `checkpoint.traj` 路径，并设置本次额外步数后，仍执行相同命令：

```bash
sbatch -p GPU submit_mace_sim.slurm
```

也可以临时覆盖：

```bash
sbatch -p GPU submit_mace_sim.slurm --restart /path/to/checkpoint.traj --steps 5000
```

续跑须保持模型、精度、边界等相容，并使 `structure.repeat` 为 `[1,1,1]`。
坐标和动量会延续，恒温器随机数重新初始化，不保证逐位一致。

## 其他可选命令

```bash
# 查看帮助
bash submit_mace_sim.slurm --help

# 使用另一个配置文件
sbatch -p GPU submit_mace_sim.slurm --config another_config.json

# 只在本机用CPU预检，仍不计算能量
bash submit_mace_sim.slurm --device cpu --check
```

直接 Bash 运行且不带 `--init`、`--check` 或 `--help` 会在执行命令的机器上开始计算，使用 JSON 中的设备和线程设置。

集群参数可查 [Slurm sbatch 官方说明](https://slurm.schedmd.com/sbatch.html)。
