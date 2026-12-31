# 离线实验报告

把已有的实验结果排成可折叠的图表。下例可离线运行，所有读数均为合成数据。

```bash
python3 -B scripts/report.py --demo --out example.html
python3 -B scripts/report.py --demo --lang en --out example-en.html
```

要查看自己的实验，先将各命令输出的 JSON 对象分别保存为文件。支持 `autotune` 的决策报告、`profile-trace --json`、`compare --json`、`service-report --json` 和 `media-report --json`。逐条请求的 JSONL、原始时间线与调优状态文件应先交给对应工具处理。

```bash
python3 -B scripts/report.py trials.json timeline-summary.json comparison.json service.json media.json --out review.html
```

- 可以只提供一份。按命令行顺序分节，最多 16 份、总计 16 MiB。请选用新文件名。默认中文，英文加 `--lang en`。
- 用目录跳转，单击标题折叠，勾选精简表格隐藏图条与摘要。窄屏可横向滚动表格。打印前展开要查看的部分。
- 同页输入可能来自不同模型、设备或负载。报告分别显示合成演示、本地准备和待核实的导入数据。缺失读数显示为破折号。不要跨节比较条长。
- 调优条形按每个候选相对当时基线的配对变化绘制，向右为该次目标改善，需同时看决策和拒绝原因。原始参数名按本节首次出现顺序替换为 P1、P2 等，按实验序号回查原报告。
- 页面仅含本地 HTML、CSS 和内嵌 SVG。图表使用固定标签与数值，省去路径、构建、请求文本和模型名称。公开前仍要核对指标是否允许分享。摘要不复核原始请求，也不批准部署。

新版决策报告区分当轮收益与合并复测后的统计。P1 + P2 表示本次一起修改两项。检查合并胜出数、波动幅度和汇总变化，尤其注意少量慢轮拖累总吞吐的情况。旧报告缺少的合并数据用破折号表示。CPU 算子表和阶段表按两种视角展示同一段轨迹。
