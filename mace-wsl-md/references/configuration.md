# 配置与运行

每个体系建一个项目目录。结构文件和 `config.json` 可编辑；通常无需修改 Python。

## 常用命令

在目标 WSL Python 环境中创建项目：

```bash
python /path/to/mace-wsl-md/scripts/init_project.py --out ./my_system --sample cu
cd my_system
bash run.sh --check
bash run.sh --steps 20
# 上一次任务结束后，再运行较长任务：
bash run.sh --steps 5000
tail -f runs/latest/run.log
```

`run.sh` 固定使用项目创建时的 Python；可用 `MACE_PYTHON=/path/to/python bash run.sh` 临时覆盖。
`Ctrl+C` 只退出 `tail`。停止计算时，确认具体输出目录及 PID 后对该 PID 发 SIGTERM；最近检查点仍可用，但强制退出未必写出 summary。
`runs/latest` 指向最新任务；长期引用使用实际目录名。

只读预检 `--check` 不获得计算锁、不加载模型、不评价能量。`--device cpu`、`--steps N`、`--output-root PATH` 可临时覆盖配置，不改原 JSON。CLI 路径相对当前目录；JSON 路径相对配置文件。

## 配置字段

顶层只接受 `schema_version`、`name`、`structure`、`model`、`run`、`runtime`。未知字段直接报错，避免拼错参数却使用默认值。

| 配置项 | 含义与默认值 |
|---|---|
| `structure.file` | 必填输入结构文件；支持 ASE 可读的 POSCAR/CIF/XYZ/extxyz/traj |
| `structure.format` | 默认 null，自动识别；不明确时指定 ASE 格式名 |
| `structure.index` | 默认 -1，读最后一帧 |
| `structure.repeat` | 默认 `[1,1,1]`；复制已有晶胞，不生成扭转结构 |
| `structure.pbc` | 默认 null，保留文件边界；二维薄层常需显式 `[true,true,false]` |
| `model.family` | `mp`、`off` 或 `local`；默认 `mp` |
| `model.name` | 必须明确选取；默认 `small`。mp 的 small/medium/large 是原 MP-0；其他名称由当前 MACE 版本验证 |
| `model.path` | local 时填写可信 `.model` 路径；foundation 模型时为 null |
| `model.head` | 多头模型的 head；默认 null；填写不存在的 head 会拒绝运行 |
| `model.dtype` | `float32` 或 `float64`；默认 float32，改变后重新测试显存与数值表现 |
| `model.trusted` | 确认模型来源可信后设 true；模板是官方模型。加载过程使用完整 Python 对象 |
| `model.dispersion` | 默认 false；true 需要 torch-dftd。OFF 拒绝额外 D3；自训练模型须确认没有重复计入 |
| `model.dispersion_xc` / `dispersion_damping` | 默认 pbe / bj；不是可通用于所有势函数的自动物理选择 |
| `model.enable_cueq` | 默认 false；true 需要兼容的 CuEq 依赖 |
| `run.mode` | `single_point`、`relax`、`md`；默认 md |
| `run.steps` | MD 步数，默认 20；续跑时表示额外步数 |
| `run.temperature_K` | 默认 300 K；Langevin 目标温度，不保证每一帧正好等于此值 |
| `run.timestep_fs` | 默认 1 fs；步长必须按材料/原子质量/温度验证 |
| `run.friction_per_fs` | 默认 0.002 fs^-1，转换成 ASE 内部时间单位 |
| `run.seed` | 默认 2026；随机初始化和 Langevin RNG 的种子 |
| `run.fix_com` | 默认 true，MD 添加 FixCom；已有约束保留。固定原子等复杂约束需自行检查是否适合再固定质心 |
| `run.log_interval` / `trajectory_interval` | 默认 10 / 20 步；检查点随轨迹帧更新，结束时总会保存最后状态 |
| `run.restart` | 默认 null；填写本工具 checkpoint.traj 的路径，要求模型指纹一致 |
| `run.fmax_eV_A` / `relax_max_steps` | 固定晶胞 FIRE 弛豫的阈值和步数上限，默认 0.05 eV/A、200 步 |
| `runtime.device` / `threads` | 默认 cuda / 2；CPU 验证可设 cpu |
| `runtime.memory_fraction` | PyTorch 分配器上限，默认 0.8；不等同于全系统显存硬隔离 |
| `runtime.expandable_segments` | 默认 true，缓解显存碎片；已有 PYTORCH_ALLOC_CONF 会被保留 |
| `runtime.output_root` | 默认配置旁的 runs；每次创建唯一子目录 |
| `runtime.gpu_lock_file` | 默认在用户缓存目录下。共用一张 GPU 的作业可指定同一个锁文件。 |

### 换体系

将新文件放入 `inputs/`，修改 `structure.file`、`pbc` 和需要的 `repeat`。工具不自动添加真空、改变层间距或调整晶格；这些信息应在输入结构中准备好。普通 XYZ 通常不携带周期晶胞，周期计算请用 extxyz、CIF、POSCAR 等包含晶胞的格式。

### 换模型

MP-0 medium：修改 `model.name` 为 `medium`。
自训练模型：设 `family: local`、`path: models/my.model`、`name: null`，确认来源后设 `trusted: true`。训练截断半径和网络结构不能当作运行参数随意改动。
不要因模型能覆盖元素就认为其对界面、缺陷、相变或层间作用已经验证准确。

### 续跑

```bash
bash run.sh --restart /absolute/path/to/old_run/checkpoint.traj --steps 5000
```

保持相同模型、精度、色散配置；`repeat` 必须为 `[1,1,1]`。坐标、速度、约束和晶胞会保留，恒温器 RNG 重新初始化，不是逐位一致续跑。
换势函数时不要使用 `restart`，而应把旧检查点作为新 `structure.file`，按新任务重新初始化 MD 速度。
旧版 `run_large_heterojunction_md.py` 的检查点没有新工具指纹，不能直接当作新工具的 restart；可作为结构输入开始新任务。

## 输出与状态

- `config.resolved.json`、`source/`、`run_mace.snapshot.py`：实际配置、输入和代码快照。
- `provenance.json`：输入/代码哈希、模型配置指纹；本地模型指纹包括权重文件 SHA256。Foundation 模型记录选择器；跨版本严格复现应固定并保留本地权重。
- `run.log`、`status.json`、`summary.json`：日志、状态、最终结果。只有 complete 表示请求完成；relax 的 not_converged 表示到达步数上限但未收敛。
- `trajectory.traj`、`checkpoint.traj`：带能量、原始力、坐标、速度的快照；检查点原子替换写入。
- `final.extxyz`：最终结构和结果；晶胞满秩时另写 `final.vasp`，VASP 文件只用于结构交换，不用于保留重启状态。
- `optimization.log`：relax 的收敛记录。该模式只弛豫原子坐标，不改变晶胞。

D3、CuEq、MACE-OFF 或其他新模型需要各自验证；未安装依赖会明确报错，不会自动安装或静默关闭功能。

结构长度使用 Angstrom，势能使用 eV、力使用 eV/Angstrom。自训练模型须匹配这些单位；本入口没有自动单位换算。

维护 API 时参考 [MACE ASE 文档](https://mace-docs.readthedocs.io/en/latest/guide/ase.html) 和 [官方基础模型文档](https://mace-docs.readthedocs.io/en/latest/guide/foundation_models.html)，并以实际安装版本验证。
