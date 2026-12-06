# 绘图与拼图

用已有的预测与参考数据画能量、力、应力比较图，或将多幅图片拼成论文图。配置模板 [INPUT](INPUT) 展示可调整的模型、性质、单位、配色、尺寸和输出目录。

1. 将本目录的 `INPUT` 复制到自己的绘图任务文件夹。
2. 编辑 `[run]` 中的步骤及其对应的 `[plot]`、`[stitch]` 参数。输入及输出路径以任务文件夹为起点。
3. 将 `PIPELINE_HOME` 设为本仓库中 `pipeline` 文件夹的绝对路径，在含 `INPUT` 的任务文件夹执行下列命令。

```bash
python "$PIPELINE_HOME/run_figures.py"
```

只需拼图时选择 `stitch`，并在 `[stitch]` 中按显示顺序填写自己的图件。单独绘图的 JSON 模板见 [plot.example.json](plot_efs/plot.example.json)。
