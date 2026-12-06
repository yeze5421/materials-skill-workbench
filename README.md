# 科研计算工作台

在 WSL 中管理材料计算任务的本地工作台。界面可预览输入、提交作业、查看日志，或将多个步骤连接成工作流。工作台从 `project/` 的上一级目录发现各个 Skill。

## 启动界面

在安装了 WSL 的 Windows 上双击 [启动工作台.cmd](project/启动工作台.cmd)。在 Linux 或 WSL 中，也可以从仓库根目录执行：

```bash
bash project/serve.sh 8876
```

在浏览器打开 `http://127.0.0.1:8876/`。此命令使用自选端口，适合在机器已有工作台时试用。服务使用 Python 3，计算工具使用各自所需的环境。启动服务前可设置 `SKILL_PROJECT_PYTHON`，值为科学计算环境中 Python 解释器的绝对路径。界面和任务操作详见[工作台说明](project/README.md)。

## 工具目录

| 工具 | 作用 |
| --- | --- |
| [vasp-gpu-batch](vasp-gpu-batch/) | 在单张 GPU 上按清单逐帧运行 VASP 静态计算，校验并合并标签 |
| [vasp-to-train](vasp-to-train/) | 从完成的 VASP 静态结果提取能量、原子力与应力 |
| [mace_Fine-tuning_omat](mace_Fine-tuning_omat/) | 用基础 MACE 模型和标注结构准备微调任务 |
| [mace_nep_submit](mace_nep_submit/) | 配置和运行 MACE 或 NEP 训练任务 |
| [mlip-compare](mlip-compare/) | 用已训练模型预测参考集，比较能量、力和应力误差 |
| [mace-wsl-md](mace-wsl-md/) | 使用 MACE 进行单点、弛豫和分子动力学模拟 |
| [mlip-phonon](mlip-phonon/) | 对照模型与 DFT 参考声子谱 |
| [pipeline](pipeline/) | 根据配置绘制结果图或拼图 |

计算前按所用工具的说明配置依赖。VASP 批量标注需要本机已配置的 VASP、MPI、GPU 环境及相应赝势，在任务 `INPUT` 中填写自己的 `launcher`。训练与预测需要使用者提供相应数据和模型权重。作业目录可以位于仓库外，通过工作台选择。
