# MACE-OMAT 微调模板

在 Linux 或 WSL 中激活已安装 MACE 的 Python 环境，从仓库根目录复制模板到新的作业目录。

```bash
job_dir=$(mktemp -d "$HOME/mace-job-XXXXXX")
cp -a mace_Fine-tuning_omat/mace_finetune_template/. "$job_dir/"
cd "$job_dir"
sha256sum -c SHA256SUMS
```

## 选择基础模型

将自己准备的 OMAT 检查点放在配置指定的位置。

```bash
mkdir -p models
cp /path/to/foundation.model models/foundation.model
```

已有权重也可以直接引用。此时跳过上面的复制，把 `config.yaml` 中 `model` 下的 `file` 改为权重的 WSL 绝对路径。换模型时选来源可信、能被当前 MACE 环境加载且覆盖新材料元素的权重。`head: null` 会在正式运行时选择模型唯一的输出头；如果模型有多个输出头，请填写要微调的名称。

## 第三步　准备训练数据，按手头情况选一种

**A. 手里只有一个训练池，比如一份新的 `train.xyz`。** 粘贴下面两行，按提示输入该文件的 WSL 路径。程序会新建 `data/`，示例命令取约 20% 的结构做验证，其余用于训练。100 个结构就分为 80 个训练、20 个验证。若想指定验证数量，可把 `--valid-fraction 0.2` 换成例如 `--valid-count 10`。

```bash
read -r -e -p '请输入训练池的 WSL 绝对路径：' train_pool
python prepare_data.py --pool "$train_pool" --valid-fraction 0.2 --seed 123 --output data
```

**B. 已经有训练集、验证集和划分记录。** 沿用原划分即可。如果已有数据按下面的命名存放，将路径设为你的划分目录。

```bash
ase_data=/path/to/previous_split
mkdir data &&
  cp "$ase_data/train.xyz" data/pool.xyz &&
  cp "$ase_data/fit_train.xyz" data/train.xyz &&
  cp "$ase_data/valid.xyz" data/valid.xyz &&
  cp "$ase_data/frame_map.csv" data/frame_map.csv
```

两种方式对应相同的四项输入：`pool.xyz` 是完整池，`train.xyz` 用于更新权重，`valid.xyz` 用于验证，`frame_map.csv` 记录每个结构的归属。映射表至少含 `ordered_index`（从 1 开始的池内序号）和 `role`（`train` 或 `valid`）。若已有文件放在别处，也可以在 `config.yaml` 中直接填这四个路径。属于同一轨迹或同一母结构的相近样本，宜按来源分组划分。最终计算测试误差的结构应独立保留。

## 第四步　改配置，检查后手动提交

用 `nano config.yaml` 打开作业配置。对照下面几项，保存时按 `Ctrl+O`、回车，再按 `Ctrl+X` 退出。

| 要核对什么 | 下次怎么填 |
| --- | --- |
| 任务名 `name` | 改成能认出来的名字，例如 `omat0_ase_N100_efs`。导出的模型也会使用这个名字。 |
| `model.file` 和 `data` 下的四个路径 | 按前面步骤放好文件后，可以沿用默认路径。配置里的相对路径都从 `config.yaml` 所在目录算起。 |
| 数据数量 | `expected_pool`、`expected_train`、`expected_valid` 留 `null`，程序会自动数。已有明确划分时也可填预期数量，让程序帮你核对。 |
| 三个参考值的字段名 | 默认是 `REF_energy`、`force`、`REF_stress`。若文件里叫别的名字，分别改 `energy_key`、`forces_key`、`stress_key`。每帧需要三维周期晶胞、总能量（eV）、每原子的力（eV/Å）和拉伸为正的应力（eV/Å³）。 |
| 训练参数 | `training.device` 默认 `cuda`。需要时改 `lr`（学习率）、`batch_size`（每批结构数）、`max_num_epochs`（最多训练轮数）。换机器时也核对 `python.path`。 |

**只检查准备情况**时运行下面这条。它读取文件并核对标签、数量、训练和验证的划分、模型文件摘要，模型加载和 GPU 训练在正式启动时进行。

```bash
bash run.sh --check
```

**决定开始训练**时，再运行下面这条。它在 WSL 后台启动一次新训练，并打印进程号、启动日志路径和查看进度的命令。

```bash
bash submit.sh --execute
```

完成后，打开本次 `runs/RUN_…/manifest.json`，`status` 为 `complete` 表示成功。**微调后的模型**在同一次运行的 `models/<任务名>.model`。例如任务名为 `omat0_ase_N100_efs` 时，导出的文件名就是 `omat0_ase_N100_efs.model`。

## 每个文件和文件夹有什么用？

复制后有以下 9 个文件。`data/`、`models/` 是准备输入时创建的；`jobs/`、`runs/` 会在提交或训练时出现。

| 文件或目录 | 作用 | 下次怎么处理 |
| --- | --- | --- |
| `data/` | 放本次训练池、训练集、验证集和划分记录。 | 换数据时换这一组输入。 |
| `models/` | 默认存放基础权重 `foundation.model`，是微调的起点。 | 用同一基础模型时可以复用。 |
| `config.yaml` | 指定模型、数据、训练参数和结果目录。 | **每次主要检查、修改这个文件。** |
| `python.path` | 告诉脚本用哪个 Python。模板默认写 `python`，使用当前激活环境里的解释器。 | 同一环境可复用，也可填解释器的绝对路径。 |
| `README.md` | 你正在看的操作说明。 | 复制后可以随时查。 |
| `prepare_data.py` | 将一份完整训练池拆成训练集和验证集，生成映射和来源记录。 | 只有需要重新划分数据时才用。 |
| `run.sh` | 前台运行入口。`--check` 检查输入，`--execute` 在当前终端训练。 | 脚本原样复用。 |
| `submit.sh` | 本机后台提交入口，先检查输入，然后调用 `run.sh` 启动训练。 | 在 WSL 手动提交时用它。 |
| `submit.slurm` | 向 Slurm 集群提交训练。 | 在服务器的作业目录用 `sbatch submit.slurm`，按集群要求调整资源。 |
| `train.py` | 读取配置，核对输入，调用 MACE 微调并保存日志和导出模型。 | 脚本原样复用。 |
| `SHA256SUMS` | 记录模板文件发布时的校验值。刚复制时可用 `sha256sum -c SHA256SUMS` 核对，之后修改配置会改变对应校验值。 | 用于核对原始模板。 |
| `jobs/` | 存放本地后台提交的进程号和 `launch.log`。 | 每次提交会生成新的记录。 |
| `runs/` | 每次正式训练各有一个 `RUN_…` 子目录，里面有 `training.log`、配置快照、完成状态和微调权重。 | 到对应的那次运行里取结果。 |
