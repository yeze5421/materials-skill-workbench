# 工作台的 INPUT 怎么写

`INPUT` 用来记录本次任务要使用的 Skill、输入文件和输出位置。模型测试可以将计算参数放在单独的 `compare.yaml`，再在 `INPUT` 中填写该参数文件的路径：

```yaml
skill: mlip-compare
parameters: ./compare.yaml
inputs:
  model: /模型路径/model.model
  test_set: /测试集路径/test.xyz
output: ./results
```

`parameters` 可省略。需要指定 GPU、精度、参考数据约定或分析参数时，再选择已有的 `compare.yaml`。工作台的“写 INPUT”会先预览并核对你填写的路径，然后由你确认保存。

**多模型预测**使用同一份参考测试集。`id` 是报告中的唯一标识，`label` 是显示名。有配套训练清单的模型可自动读取来源，没有可验证记录的权重需要提供对应后端、训练来源等实际信息。

```yaml
skill: mlip-compare
inputs:
  models:
    - {id: mc, label: MC-rattle, file: ../model_a/models/model_a.model}
    - {id: mivs, label: MIVS, file: ../model_b/models/model_b.model}
  test_set: ../data/test.xyz
output: ./results
```

**用预测结果画图**可直接填写包含 `manifest.json` 和 `prediction_report.json` 的具体 MLIP-Compare 运行目录。工作台的 **读取可选结果** 按钮会列出报告中的成功组合。若只含一个成功组合且没有跳过的模型，手写时可省略 `model_id` 和 `test_id`。也可逐项使用已保存的预测 NPZ 或 CSV。下例的两个模型来自同一次运行。

```yaml
skill: pipeline
inputs:
  models:
    - {name: MC-rattle, run: ../results/运行目录名, model_id: mc}
    - {name: MIVS, run: ../results/运行目录名, model_id: mivs}
output: ./pic
```

需要调整图型、展示的性质、颜色或清晰度时，选择已有 `plot.toml`。绘图仍要求同图的各模型能对齐结构和参考值，输出目录包括 `08_metrics_summary.csv` 横向误差表。

MD、OMAT 微调和绘图也可以采用同样的结构，各自填写需要的文件：

```yaml
# 分子动力学
skill: mace-wsl-md
parameters: ./md.json
inputs:
  structure: /结构路径/start.xyz
  model: /模型路径/model.model
output: ./runs
```

```yaml
# OMAT 微调
skill: mace_Fine-tuning_omat
parameters: ./finetune.yaml
inputs:
  model: /模型路径/foundation.model
  pool: /数据路径/pool.xyz
  train: /数据路径/train.xyz
  valid: /数据路径/valid.xyz
  frame_map: /数据路径/frame_map.csv
output: ./runs
```

```yaml
# 绘制预测结果
skill: pipeline
parameters: ./plot.toml
inputs:
  models:
    - name: model
      file: /预测结果路径/prediction_values.csv
output: ./pictures
```

MD 的温度和步数放在 md.json，微调的学习率和轮数放在 finetune.yaml，绘图的颜色、图型和分辨率放在 plot.toml。拼图时可以用 `inputs.images` 指定图片。旧任务中的原生配置仍可使用，下面保留了原生示例。

```yaml
# 从头训练 MACE 或 NEP
skill: mace_nep_submit
parameters: ./mace.yaml
inputs:
  data: /数据路径/train.xyz
output: ./training_run
```

```yaml
# VASP 数据转换
skill: vasp-to-train
parameters: ./vasp.yaml
inputs:
  source: /VASP计算目录
output: ./train.xyz
```

创建独立参数文件时，可复制对应模板到任务目录并修改。INPUT 的输入、输出路径覆盖参数模板里的相应路径，计算设置保留在参数文件中。相对路径以各自文件所在目录为起点。

| Skill | 参数模板 | 可调整内容 |
| --- | --- | --- |
| 模型测试与误差比较 | [compare.parameters.example.yaml](../mlip-compare/compare.parameters.example.yaml) | 设备、精度、误差统计、参考数据约定 |
| MACE 模拟 | [config.example.json](../mace-wsl-md/config.example.json) | 温度、步数、时间步长、设备等 |
| MACE 模型微调 | [config.yaml](../mace_Fine-tuning_omat/mace_finetune_template/config.yaml) | 训练轮次、学习率、目标权重等 |
| MACE 从头训练 | [mace.yaml](../mace_nep_submit/mace.yaml) | 网络结构、训练轮次、损失权重等 |
| NEP 从头训练 | [nep.in](../mace_nep_submit/nep.in) | NEP 训练参数 |
| 绘图与拼图 | [INPUT](../pipeline/INPUT) | 图型、颜色、分辨率及拼图方式，可另存为 plot.toml |
| VASP 数据转换 | [vasp.parameters.yaml](../vasp-to-train/vasp.parameters.yaml) | 能量类型、递归搜索、部分数据处理和结构容差 |

MD 与微调模板保留了原生参数格式，其中的模型及数据路径由 INPUT 中对应的字段覆盖。微调时应同时核对基础模型的可信声明和 SHA-256。训练使用 .in 参数文件时选择 NEP，使用 .yaml 时选择 MACE。

`INPUT` 放在**这次任务的文件夹**里。文件名告诉工作台去哪里读，文件里的字段告诉它该选哪个 Skill。选中以后，工作台会调用 Skill 库里的脚本，你只需要准备配置和它要读取的模型、结构或数据。

## 让 DeepSeek 按你的要求写 INPUT

打开本次任务目录，点“工作目录”旁的 **写 INPUT**。首次使用时可在草稿窗口的 **DeepSeek 连接设置** 填入 API Key。写下实验目的、模型与数据的位置，以及你想固定的参数，再点 **生成草稿**。工作台会自动读取这份指南和 Skill 模板。也可以直接在助手的“自动识别”模式下说“帮我写一个跑 MD 的 INPUT”，进入同一个草稿窗口。

以 ASE 微调模型为例，可以这样写（把示例路径换成自己的文件）：

> 帮我写一个 MD 的 INPUT。模型用 ./model.model，结构用 ./structure.xyz 的第一帧。300 K，步长 0.5 fs，共 5 步，CPU 2 线程。输出到当前目录的 runs。

也可以写“帮我写从头训练 MACE 的 INPUT，用当前目录的 train.xyz，单张 GPU，只跑 1 轮，训练能量和力”。已有 `INPUT` 时可以说明具体改动，例如“将 MD 改为 500 K，保留原来的模型和结构”。

检查草稿中的 Skill、输入输出路径和参数文件。缺失的文件或占位符会在预览中提示。可直接编辑文本，再点 **确认保存 INPUT**。原目录已有 `INPUT` 时需要勾选确认替换。保存后点右侧 **分步执行**，由原 Skill 检验文件并按你的确认运行。

## 下次使用的四步

1. 新建一个任务文件夹。例如在 `~/calculations` 下新建 `md_02`。
2. 从上面的表格复制对应的参数模板到任务目录，并按本次任务调整参数。使用“写 INPUT”或参照文首示例创建 **`INPUT`**，文件名全大写、没有扩展名，使用 UTF-8 纯文本。
3. 在 INPUT 中填写 Skill、参数文件、输入文件和输出位置。WSL 文件可填 `~/calculations/...`，H 盘可填 `/mnt/h/Project/...`。相对路径以各自文件所在目录为起点。把文件复制到别处后，要重新核对路径。
4. 在工作台打开**直接含有 `INPUT` 的那一层目录**，看右侧的 **INPUT 匹配**。点 **分步执行**，依次确认查找文件、检验输入、准备命令和提交运行。只想核对文件时，可以停在检验结果页。[打开本机工作台](http://127.0.0.1:8769/)

## 旧格式兼容示例

以下内容说明旧版单文件 INPUT；现有任务仍可使用。新任务优先使用上方的两文件格式。

| 我想做什么 | INPUT 格式与识别字段 | 还要准备什么 | 参数模板 |
| --- | --- | --- | --- |
| 用已有模型跑 MD | **JSON**。`structure.file` 指定结构，`run.mode` 写 `"md"` | 初始结构、可信的已训练模型；本地权重填在 `model.path` | [config.example.json](../mace-wsl-md/config.example.json) |
| 用 OMAT 做微调 | **YAML**。`model.file` 指定基础模型，`data` 有 `train`、`valid`，`training` 写训练参数 | 基础权重、完整数据池、训练集、验证集、划分表 | [config.yaml](../mace_Fine-tuning_omat/mace_finetune_template/config.yaml) |
| 从头训练 MACE | **YAML**。顶层 `model` 写 `MACE` 或 `ScaleShiftMACE`，并保留 `r_max`、`hidden_irreps`、`num_interactions`、`E0s`、`max_num_epochs`、`forces_weight` 等原生参数 | 默认读取同目录的 `train.xyz`，工作台选择 `mace` 方法，由训练入口划分训练和验证数据 | [mace.yaml](../mace_nep_submit/mace.yaml) |
| 对测试集预测并计算误差 | **YAML**。`models`、`test_sets`、`methods` 都是列表，`conventions` 声明参考标签、单位等约定 | 已训练模型、带参考值的测试集、配置中列出的训练来源及分析设置 | [compare.example.yaml](../mlip-compare/compare.example.yaml) |
| 用预测结果画图或拼图 | **TOML**。`[run]` 选步骤，`[plot]` 写绘图参数，`[stitch]` 写拼图参数 | 绘制预测对比图用结果 CSV 或 NPZ；单独拼图用已有图片 | [绘图与拼图完整模板](../pipeline/INPUT) |

上表和下面的完整示例用于已有的原生配置。新任务可以使用文首的两文件格式。旧任务继续按原格式读取，修改前请核对实际模型、数据和输出路径。

## 旧格式：用已有模型跑 MD

下面的 JSON 使用相对路径。把对应模型与结构放入任务目录，并将 JSON 保存为 `INPUT` 后即可检验。JSON 的键名和字符串用英文双引号，最后一个字段后面不加逗号。

```json
{
  "schema_version": 1,
  "name": "ase_omat_md_smoke",
  "structure": {
    "file": "./structure.xyz",
    "format": "extxyz",
    "index": 0
  },
  "model": {
    "family": "local",
    "path": "./model.model",
    "trusted": true,
    "dtype": "float64"
  },
  "run": {
    "mode": "md",
    "temperature_K": 300,
    "timestep_fs": 0.5,
    "steps": 5
  },
  "runtime": {
    "device": "cpu",
    "threads": 2,
    "output_root": "runs"
  }
}
```

`index: 0` 表示取测试文件的**第一个结构**作为起点。换实验通常改 `file`、`path`、温度和步数。工作台的设备栏选“配置文件指定”时使用这里的 CPU；手选 `cuda` 时，提交设置会覆盖文件里的设备。单点计算和固定晶胞弛豫也用这套 JSON，把 `run.mode` 分别写为 `"single_point"` 或 `"relax"`。

## 旧格式：做微调和从头训练时改哪些地方

**OMAT 微调**用的是分层 YAML，缩进用空格。以随附的微调配置模板为底稿，优先改下面三处。

- **模型**。`model.file` 指向起始的 OMAT 权重。换权重时同步核对 `model.sha256` 和 `model.head`。填入旧模型的哈希会导致新模型校验失败。
- **数据**。`data.pool` 是完整池，`data.train` 和 `data.valid` 是已划分的训练集和验证集，`data.frame_map` 是对应的划分表。四个文件可以放在原处，写它们的 WSL 绝对路径即可。换数据量时同步核对 `expected_pool`、`expected_train`、`expected_valid`。能量、力、应力的字段名和单位也要与新数据一致。
- **训练**。轮数在 `training.max_num_epochs`，设备在 `training.device`。冒烟测试可以使用少量已标注结构，设置 CPU 和 1 轮训练。[完整微调配置模板](../mace_Fine-tuning_omat/mace_finetune_template/config.yaml)

**从头训练 MACE** 用的是平铺 YAML。`max_num_epochs`、`batch_size`、`lr`、`device` 都写在顶层。当前入口使用单张 GPU，训练目标是能量和力。保留模板的网络参数；`foundation_model` 属于使用基础权重的另一种训练方式，`train_file`、`valid_file` 和 `test_file` 由这个入口管理。[完整从头训练配置模板](../mace_nep_submit/mace.yaml)

如果已有含 `INPUT` 和 `train.xyz` 的 `~/calculations/train_smoke` 任务，想在 WSL 里重复冒烟测试，可以先执行这三行。它们只准备文件，提交仍由你在工作台确认。

```bash
cd ~/calculations
mkdir -p train_smoke_02
cp -i train_smoke/INPUT train_smoke/train.xyz train_smoke_02/
```

要换数据，用自己的 `train.xyz` 替换新目录里的示例文件。当前入口使用全周期、带晶胞的扩展 XYZ，每帧有一致的 `energy` 和 `REF_energy`，原子列有 `species`、`pos` 和 `force`。等新目录选中 **MACE 与 NEP 训练**，核对方法是 **mace**。示例的 `max_num_epochs: 1` 用于冒烟测试，正式训练时按本次实验调整。重复在同一目录提交时，要选一个尚未存在的结果目录。

## 旧格式：用一个模型预测另一个测试集

从验证目录里已有的 `compare.yaml` 复制一份，放进新的预测目录并命名为 `INPUT`。保留模板里的 `analysis` 和 `methods` 等设置，优先核对以下三处。

1. `models` 列表中的 `file` 指向要评估的权重，例如新导出的 `.model`。换模型时，同步核对它关联的训练方法、训练数据来源和模型记录。
2. `test_sets` 列表中的 `path` 指向这次的测试集。一个文件可以包含许多结构，例如可在一个 extxyz 文件中保存 100 个测试结构。
3. `conventions` 说明从测试文件哪里读参考值。这套 ASE 数据的 `energy_key` 是 `REF_energy`，`forces_key` 是 `force`，`stress_key` 是 `REF_stress`。换数据时按新文件核对键名、应力单位和正负号。[比较配置模板](../mlip-compare/compare.example.yaml)

## 旧格式：把已有预测结果画成图

下面的 TOML 读取已经生成的 ASE 预测表。`models` 里的 `file` 在这里指**预测结果表**。要换图就改数据表、性质、图型或输出目录。

```toml
[run]
steps = ["plot"]

[plot]
models = [{ name = "ASE 微调 OMAT", file = "./prediction_values.csv" }]
properties = ["energy", "forces", "stress"]
figures = ["overview"]
formats = ["png"]
out = "pic"
dpi = 600
```

只拼图时写 `steps = ["stitch"]`，在 `[stitch]` 里写 `images` 和 `output`。要先画再拼，用 `steps = ["plot", "stitch"]`，同时保留两个分区，并让 `images` 指向第一步实际生成的图片。[拼图参数示例](../pipeline/INPUT)

## 新加的 Skill 和没有匹配时的处理

- **自己的脚本**。在右侧 **＋ 添加 Skill** 登记脚本。在 Skill 原目录放一份结构化的 `INPUT` 示例，在任务目录放本次 `INPUT`。本机会比对格式、字段名和字段值的类型，模板至少要有两个可比对的字段。值和文件路径可以换。脚本自行读取当前目录的 `INPUT`；如果脚本要求 `--config INPUT`，就在运行设置的“脚本参数”中填写。
- **是否要写 `skill:`**。文首的两文件格式需要写对应的 Skill ID。旧版原生配置按内容识别，按原格式保留即可。自定义脚本使用其登记时约定的输入格式。
- **NEP 和 VASP**。原生 `nep.in` 使用 NEP 自己的语法。可手选 **MACE 与 NEP 训练 → nep**，提供 `train.xyz` 和 `nep.in`。VASP 数据转换可直接选择计算目录并手选 **VASP 数据转换**，准备 `POSCAR + OUTCAR`，或 `POSCAR + vasprun.xml + OSZICAR`。
- **页面显示“没有 INPUT”或“多个匹配”**。先检查所在目录、扩展名和文件格式，再核对候选。对陌生格式可点 **让 DeepSeek 判断**，它使用 `INPUT` 节选和已注册工具说明来推荐。需要设置 API Key。若已识别成功却在“检验输入”失败，按该步日志检查缺少的文件、路径或字段。

也可以在助手的“自动识别”模式里输入 **“根据当前目录的 INPUT 推荐 Skill，并告诉我原因。”** 确定用途后再输入 **“按当前目录的 INPUT 分步运行，每一步让我确认。”**
