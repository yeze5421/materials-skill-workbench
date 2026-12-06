# 模型测试与误差比较

工作台用 MACE 或 NEP 势对带参考能量、力、应力的测试结构做预测，比较多组误差并记录数据覆盖、结构重叠与有限差分自检结果。

## 独立运行

在 Bash 中进入存放测试任务的目录，将 `MLIP_COMPARE_HOME` 设置为本仓库中 `mlip-compare` 文件夹的绝对路径。创建配置并填入自己的模型、测试结构、参考值和输出位置。配置中的相对路径以配置文件为起点。

```bash
bash "$MLIP_COMPARE_HOME/run_compare.sh" --init
# 编辑本目录的 compare.yaml
bash "$MLIP_COMPARE_HOME/run_compare.sh" --config compare.yaml --check
bash "$MLIP_COMPARE_HOME/run_compare.sh" --config compare.yaml --execute
```

需要同时生成图件时，在执行命令末尾追加 `--plots`。多模型配置见 [multi_models.example.yaml](multi_models.example.yaml)，多组配置见 [batch.example.yaml](batch.example.yaml)。[SKILL.md](SKILL.md) 包含单位、参考值、测试覆盖率和运行结果的核对方法。

在安装了计算后端及项目依赖的 Python 环境运行，可通过 `MLIP_COMPARE_PYTHON` 指定解释器。Slurm 用户可在任务目录设置 `MLIP_COMPARE_HOME` 后调用 `sbatch "$MLIP_COMPARE_HOME/submit_compare.slurm"`。
