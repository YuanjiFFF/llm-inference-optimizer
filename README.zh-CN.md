# LLM Inference Optimizer

[English](README.md) · **简体中文** · [跑一次 CPU 演示](#跑一次-cpu-演示) · [交给 Agent](#交给-agent) · [MIT 许可证](LICENSE)

**把陌生模型接进自研框架，查清并发错答，再验证提速能否经得住真实流量。**

LLM Inference Optimizer 是一套可跨编程 Agent 使用的推理优化 Skill，也是一组能独立运行的 Python 工具。它能帮你对比框架版本、分析 Prefill 和 Decode 耗时、复核压测数据。遇到「吞吐涨了，答案却变了」，还可以沿着同一条请求逐层回放，找出最早出现差异的计算步骤。

[自研框架适配](references/porting.md) · [国产加速卡](references/devices.md) · [MoE 路由](references/routes.md) · [图文与文档](references/multimodal.md) · [服务验收](references/service.md)

**一个 Python 文件就能跑演示。无需显卡、模型下载、API 密钥或第三方 Python 包。**

## 吞吐曲线看不出的缓存错误

一条请求单独运行时回答正确。上一条请求结束后，调度器把空出来的缓存槽位分给它。这时，槽位里还留着什么？

![请求 C 在第 0 步应当只有 4 个 KV 缓存位置，实际却有 22 个。重置槽位后清除了请求 A 残留的 18 个位置。](assets/cache-demo.zh-CN.svg)

在[随仓库提供的 CPU 实验](scripts/lab.py)中，第一次差异出现在**请求 C 的第 0 步、第 0 层**，异常字段是 `kv_length`。交接时重置槽位后，**144 个采样检查点全部与参考结果一致**。把三条请求倒过来跑，逐条贪婪生成的结果也保持一致。你可以在自己电脑上复现这个错误并验证修复。

## 跑一次 CPU 演示

需要 Python 3.10 或更高版本。Windows 可将 `python3` 换成 `py -3`。如果已经下载了单文件版 [inference_agent.py](https://raw.githubusercontent.com/YuanjiFFF/llm-inference-optimizer/main/inference_agent.py)，在文件所在目录执行最后一行即可。

```bash
git clone https://github.com/YuanjiFFF/llm-inference-optimizer.git
cd llm-inference-optimizer
python3 inference_agent.py lab --demo
```

查看输出中的三个字段。`fault.first.node` 应为 `kv_length`，`repair.replay.failed` 应为 `0`，`repair.reversed_order_equal` 应为 `true`。实验使用微型合成注意力模型，主动注入缓存错误。CPU 计时仅用于演示对照方法。

| 接下来可以试试 | 能看到什么 |
| --- | --- |
| `python3 inference_agent.py check` | 内置工具的离线自检结果 |
| `python3 inference_agent.py start --demo` | 项目识别示例，列出已发现的配置和待确认的问题 |
| `python3 inference_agent.py compare --demo` | 三轮性能对照示例，展示各轮波动、输出 token 核验结果和结论的局限 |

## 它能帮你解决什么问题

可以继续使用你现有的性能分析器、压测工具和推理服务。这套流程帮你决定**下一步改哪里、怎样验证、什么时候应该回退**。

| 遇到的问题 | 具体怎么查 | 操作指南 |
| --- | --- | --- |
| 自研框架还不支持这个模型，从哪开始？ | 找到模型注册入口，核对权重映射与多卡切分，再用一条请求对齐参考实现。 | [模型适配](references/porting.md) · [源码定位](references/discovery.md) |
| 为什么单条能答对，增大批量就出错？ | 固定后续 token 回放，交换请求顺序和槽位，核对 KV 缓存、递归状态与 MoE 专家选择。 | [数值核验](references/numerics.md) · [专家路由](references/routes.md) |
| 为什么加速卡利用率上不去？ | 确认实际执行的后端，分别检查 CPU 回退、无效填充、跨卡等待和计算图编译。 | [设备与后端](references/backends.md) · [昇腾专项](references/ascend.md) |
| PDF 处理变快了，有没有漏读内容？ | 核对页码、图片顺序、表格单位和引用，再分别测解析、OCR、视觉编码和生成耗时。 | [图片、PDF 与 Office](references/multimodal.md) |
| tokens/s 涨了，用户真的更快拿到正确答案了吗？ | 等量回放测引擎速度，自然回答看每秒答对数和 P95 延迟，再验证突发流量。 | [公平对照](references/benchmark.md) · [服务验收](references/service.md) |

## 把失败的优化也留下来

仓库收录 **37 条带适用条件的扩展**，以及来自 **10 家厂商的 16 条国产加速卡公开资料**。可以查阅 vLLM、SGLang、llama.cpp 的案例，也可以按昇腾、摩尔线程、寒武纪等硬件筛选。资料会区分实测结果与兼容性说明，只有同厂其他型号的记录时会单独标明。

同一个算子换了矩阵形状，原先的提速就可能变成退化。每个项目都从自己的基线出发，先核对旧经验的适用条件，再逐项实验、保留回退路径。确定版本后，用[未参与调优的样本](references/holdout.md)独立验收。

```bash
python3 inference_agent.py device-cases --hardware 910B3
python3 inference_agent.py device-cases --modality vl
python3 inference_agent.py extensions --cases
```

[公开实验](references/public.md) · [国产卡索引](references/devices.md) · [选择优化方向](references/optimization.md) · [跨项目复用经验](references/transfer.md)

## 交给 Agent

两种接入方式任选一种。可以直接让能读取文件的 Agent 阅读完整仓库里的 [SKILL.md](SKILL.md)，也可以先预览项目级安装位置。将 `/path/to/project` 换成已有的**待优化推理项目目录**。

```bash
python3 inference_agent.py install --agent claude --project /path/to/project --dry-run
```

确认目标目录后，去掉 `--dry-run` 即可安装。可选 `claude`、`codex`、`gemini`、`opencode` 或 `agents`，具体位置见[跨 Agent 安装说明](references/agents.md)。接入后可以直接发送下面这段话。

> 帮我优化当前推理项目。先识别实际使用的模型、推理框架和硬件，保持当前精度，不开启量化或推测解码。复现基线后，每次只试一项可回退的改动。告诉我哪些题的答案变了、吞吐和 P95 延迟怎么变、如何回退。只有查不到且会影响下一步的信息再问我。

Agent 根据权限阅读代码、实施改动和执行测试。如果手里只有日志，也可以直接让它复核压测结果。目标硬件的实际性能需要上机测量。

## 直接使用命令行

```bash
python3 inference_agent.py start --project /path/to/project --goal optimize --no-quantization --no-speculative
```

这条命令只读本地信息，不导入目标项目代码、不修改源码、不启动服务。两个限制参数用于记录实验约束。需要交互确认时加 `--ask`，接入新模型时用 `--goal port`，排查异常时用 `--goal diagnose`。更多用法见[命令行指南](inference_agent.md)。

<details>
<summary><strong>可选依赖与数据边界</strong></summary>

离线演示和基础扫描只需 Python 标准库。文本 HTTP 采集使用 `aiohttp`，图片检查使用 `Pillow`，PDF 检查使用 `PyMuPDF`，OCR 需要本机 Tesseract 及相应语言包。按需安装即可。

图文探针默认只在本地准备请求。显式添加 `--send` 才会把原图发给本机服务。实测前请核实目标地址、授权和资源预算。请勿将凭据、权重、原始请求、文档和私有运行记录提交到公开仓库或 Issue。

</details>

## 贡献一个案例

能稳定复现的性能退化和提速同样值得记录。欢迎[提交 Issue](https://github.com/YuanjiFFF/llm-inference-optimizer/issues) 或按[扩展指南](references/extensions.md)添加案例。请注明模型版本、运行环境、硬件、精度、负载、基线、改动结果和回退条件，并给出一个**不适用**的场景。

<details>
<summary><strong>验证源码并重新生成单文件版</strong></summary>

先修改[脚本](scripts/)、[操作指南](references/)或[经验扩展](assets/extensions/)，再从仓库根目录执行以下命令。请使用尚不存在的输出文件名，核对生成结果后再更新仓库中的发行文件。

```bash
python3 -B scripts/self_check.py
python3 -B scripts/extensions.py --check
python3 -B scripts/portable.py build --out rebuilt.py
python3 -B rebuilt.py check
python3 -B rebuilt.py guide > rebuilt.md
```

</details>

## 许可证

[MIT](LICENSE) © 2026 YuanjiFFF
