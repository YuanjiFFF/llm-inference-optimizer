# LLM Inference Optimizer

An agent skill and a portable Python CLI for porting models, tracing wrong answers, and measuring inference changes on real workloads. Includes Chinese accelerator case studies and multimodal checks. Most guides are written in Chinese.

把一个陌生模型接入推理框架，先验证输出和状态，再根据真实瓶颈优化。支持自研框架、国产加速卡、MoE、图文和文档输入。可以用完整目录加载，也可以只用一个 Python 文件。

[项目接入](references/start.md) · [跨 Agent 安装](references/agents.md) · [国产卡案例](references/devices.md) · [图文与文档](references/multimodal.md) · [添加经验](references/extensions.md)

## 快速体验

需要 Python 3.10 或更高版本。以下三条命令使用标准库和合成数据，无需模型权重、GPU 或在线推理服务。Windows 可将 `python3` 换成 `py -3`。

```bash
python3 inference_agent.py check
python3 inference_agent.py start --demo
python3 inference_agent.py lab --demo
```

第一条做离线自检。第二条展示项目识别结果。第三条在 CPU 上跑小型注意力实验，演示如何发现缓存错误、建立对照和验证修复。正式报告应使用目标硬件与实际负载。

## 在自己的项目中使用

**方式一，直接交给 Agent。** 将完整目录按 [安装说明](references/agents.md) 放到对应客户端的技能目录，或让能读取本地文件的 Agent 先阅读 [SKILL.md](SKILL.md)，再给它这个任务。

> 请识别当前项目的模型、推理框架和设备，核对实际配置。先建立可复现的质量与性能基线，再逐项试验可回退的优化。保持现有精度，不自行开启量化或推测解码。记录错答、吞吐和尾延迟。无法从项目确认且会影响下一步的信息，再向我提问。

**方式二，使用单文件命令。** 将 [inference_agent.py](inference_agent.py) 放在待测项目根目录，按需阅读 [使用指南](inference_agent.md)。下面的命令只做项目识别与离线查询。

```bash
python3 inference_agent.py start --project . --goal optimize
python3 inference_agent.py device-cases --summary
python3 inference_agent.py docs multimodal
python3 inference_agent.py extensions --cases
```

有多套权重或启动配置时，加 `--ask` 交互确认。要在项目内生成 Agent 入口，先用 `python3 inference_agent.py install --agent claude --project . --dry-run` 预览，确认后去掉 `--dry-run`。支持 `claude`、`codex`、`gemini`、`opencode` 和 `agents`。

## 选择验证路径

| 任务 | 要回答的问题 | 入口 |
|---|---|---|
| 新模型接入 | 权重、分片、位置编码是否逐层一致 | [接入流程](references/porting.md) |
| 批量推理错答 | 换序、缩批、复用缓存后，第一次分叉在哪里 | [数值核验](references/numerics.md) |
| MoE 优化 | 每层入选专家和路由权重是否正确 | [专家路由](references/routes.md) |
| 国产卡适配 | 哪个后端真正执行，是否回退到 CPU | [设备和后端](references/backends.md) |
| 图片与文档 | 是否丢页、漏图、串图或遗漏表格单位 | [多模态验证](references/multimodal.md) |
| 性能验收 | 工作量、质量、并发、热身和缓存是否可比 | [对照实验](references/benchmark.md) · [服务验收](references/service.md) |

每个项目独立测量。公开实验附有来源、适用条件和局限，模型能启动、设备有驱动或测试脚本通过均不足以证明推理正确。静态检查只给出线索，修改框架与实机复测需要执行者拥有相应权限。

## 依赖与数据边界

- 基础检查、Office 结构检查和本机图文请求工具使用 Python 标准库。文本 HTTP 采集需要 `aiohttp`。
- 图片检查使用 `Pillow`，PDF 使用 `PyMuPDF`，OCR 需要本机 Tesseract 及相应语言包。按任务选择依赖。
- 图文探针默认只准备请求，显式加 `--send` 才会把原图发给本机服务。使用任何实测入口前先核实目标、授权和资源预算。
- 模型、凭据、原始文件、实验日志、私有扩展和业务样本留在本地。检查提交内容，避免把原始请求或凭据写进公开问题。

## 维护与扩展

`scripts/` 保存各命令源码，`references/` 保存操作指南，`assets/extensions/` 保存可按条件匹配的经验，`assets/devices.json` 保存设备资料。加入新模型时可先写项目级扩展并验证正例、反例和回退条件。

维护者修改源码后，运行以下命令生成新文件并自检。对照生成结果后再更新仓库根目录的单文件版本。

```bash
python3 -B scripts/self_check.py
python3 -B scripts/extensions.py --check
python3 -B scripts/portable.py build --out rebuilt.py
python3 -B rebuilt.py check
python3 -B rebuilt.py guide > rebuilt.md
```
