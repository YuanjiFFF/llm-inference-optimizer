# LLM Inference Optimizer

[English](README.md) · **简体中文** · [CPU 演示](#试跑-cpu-演示) · [接入 Agent](#接入-agent) · [共享服务器](#从共享服务器开始) · [MIT 许可证](LICENSE)

**吞吐提高了，原来答对的题还能答对吗？**

LLM Inference Optimizer 是一套适用于多种编程 Agent 的 **推理优化 Skill**，也提供独立的 **Python 命令行工具**。你可以用它把陌生模型接入自研框架，用同一批输入对比 vLLM 和 SGLang。遇到错答时，沿着请求逐层找出最早的计算差异。评估提速时，同时衡量每秒答对数和用户等待时间。

[自研框架适配](references/porting.md) · [MoE 路由](references/routes.md) · [国产加速卡](references/devices.md) · [图文与文档](references/multimodal.md) · [服务验收](references/service.md)

## 试跑 CPU 演示

只需 Python 3.10 或更高版本及标准库，无需显卡、模型权重或 API 密钥。Windows 可将 `python3` 换成 `py -3`。也可以只下载 [inference_agent.py](inference_agent.py)，在文件所在目录执行最后一行。

```bash
git clone https://github.com/YuanjiFFF/llm-inference-optimizer.git
cd llm-inference-optimizer
python3 inference_agent.py lab --demo --summary zh
```

[演示程序](scripts/lab.py)给一个微型注意力模型注入了缓存错误。请求 C 接手槽位 0 时，读到了请求 A 留下的 **18 个缓存位置**。这时 C 连第一个 token 都还没生成，内部状态就已经偏离参考结果。

![请求 C 应有 4 个 KV 缓存位置，实际却有 22 个。交接时重置槽位，清除了请求 A 残留的 18 个位置。](assets/cache-demo.zh-CN.svg)

```text
CPU 合成实验 · 请求 C · 第 0 步 · 第 0 层
kv_length  预期 4，实际 22，重置后 4
重放通过 144 个检查点，3 条请求换序后输出一致
```

去掉 `--summary zh` 可以查看完整的 JSON 对照结果和 CPU 计时。这些数字只描述本次合成实验。

## 让实测结果决定下一轮实验

```bash
python3 inference_agent.py autotune --cpu-lab > cpu-trials.json
python3 inference_agent.py report cpu-trials.json --out cpu-trials.html
```

打开 `cpu-trials.html`，看每个配置**为什么保留、复测或回退**。控制器先拦截会串请求的缓存实现，再用合成权重在本机 CPU 上交替测量正确复用缓存和全量重算的速度。每一轮从最近通过验证的版本开始。计时随机器负载变化，复跑时请换新文件名。

接入真实框架时，Agent 根据项目整理[允许调整的参数和实验预算](references/autotune.md)，[读取性能时间线](references/profiling.md)，通过指定的本地执行器运行配对实验，也可以直接核验[原始压测日志](references/benchmark.md)。**复测会保留首轮证据**，同时检查两种执行顺序、基线波动、总吞吐和单次大幅退化。测过单项后还可试验允许的双参数组合。资源恢复由执行器负责，最终版本另用独立输入验收。

旧计划默认沿用单参数搜索。升级后请使用新的状态文件，保留旧记录用于对照。

## 手头有什么，就从哪里开始

| 你现在有 | 第一步 | 能得到什么 |
| --- | --- | --- |
| 推理项目和编程 Agent | [接入 Agent](#接入-agent) | 根据实际代码、测试和硬件制定实验方案 |
| 本地项目目录 | [只读扫描项目](#只读扫描项目) | 找到候选模型和框架，列出配置冲突与待核实项 |
| 只有一台服务器 | [核对目标环境](#从共享服务器开始) | 分清设备可见性、服务活动和资源分配 |
| 压测表或截图 | [复核对比口径](references/benchmark.md) | 检查输入输出量、答案质量和尾延迟是否可比 |
| 已启动的 HTTP 服务 | [核对接口要求](references/probe.md) | 确认能否直接做本机流式测试，接口不兼容时选用替代方案 |
| Profiler 导出文件 | [分析 JSON、CSV 或 gzip](references/profiling.md) | 分组检查设备热点、独占与重叠时间 |
| 图片或扫描 PDF | [多模态端到端测试](references/multimodal.md) | 预处理耗时、首段可见文字、全程 P95 和评分 |
| 多份实验结果 | [生成离线报告](references/report.md) | 中英文可折叠图表，省略请求正文和模型名 |

## 接入 Agent

可以让能读取本地文件的 Agent 直接阅读完整仓库中的 [SKILL.md](SKILL.md)。如果想安装到项目里，把 `../my-engine` 换成**已有的待优化项目目录**，先预览安装位置。

```bash
python3 inference_agent.py install --agent codex --project "../my-engine" --dry-run
```

去掉 `--dry-run` 即可安装 `SKILL.md` 和 `inference_agent.py`。可选 `codex`、`claude`、`gemini`、`opencode` 或 `agents`，同一个客户端选一种即可。安装器不会覆盖已有同名目录。如果 Agent 没有自动识别，可以让它直接读取[安装路径](references/agents.md)下的 `SKILL.md`。

**接入后，可以直接把这段话发给 Agent**

> 用 llm-inference-optimizer 优化当前项目。先确认实际运行的模型、框架和硬件，保持精度不变。复现基线后，每次只试一项可回退的改动。告诉我哪些题的答案变了、吞吐和 P95 延迟怎么变、如何回退。只有查不到且会影响下一步的信息再问我。

命令行工具负责检查和测量。Agent 根据已有权限改代码、跑测试，实际收益要在目标环境中验证。

## 只读扫描项目

```bash
python3 inference_agent.py start --project "../my-engine" --goal optimize --no-quantization --no-speculative
```

同样将路径替换为实际项目目录。这条命令不导入项目代码、不加载权重、不启动服务。两个限制参数记录本次实验禁止量化和推测解码。需要交互补充信息时加 `--ask`。

- 先看 `selected` 是否符合实际部署，再从 `notes` 查找配置冲突。
- 如果有 `implementation.sites`，按候选文件和行号核对真实调用路径，再决定改哪里。
- `questions` 中的问题优先从项目里查。静态扫描结束后，`runtime_verified` 仍为 `false`。

**从耗时定位到源码行。** 如果是 CPU 推理框架，且已有本地 Chrome 时间线，可以用下面两条只读命令把测量结果和源码对应起来。

```bash
python3 inference_agent.py start --project "../my-engine" --goal optimize --json > source-map.json
python3 inference_agent.py profile-trace trace.json.gz --source-map source-map.json --json > profile.json
```

用 `cpu.operations[].source_indices` 查询 `implementation.kernels`，找到候选定义、调用点、循环模式和验证建议。例如，按行读取的矩阵向量乘法可以试验按输出行分块，同时保持累加顺序。修改前先确认命中实际执行路径。针对旧版 llama2.c 权重，给第一条命令加 `--headers` 可核验 28 字节文件头和预期文件大小。模型身份和运行精度仍需另查。

## 从共享服务器开始

在**目标主机或实际运行的容器**中使用单文件版运行下列命令。工具只能看到执行命令的环境。

```bash
python3 inference_agent.py environment-info
python3 inference_agent.py device-cases --hardware S4000 --summary
python3 inference_agent.py device-cases --hardware BR166C --summary
```

第一条命令读取本机运行环境线索，不会自动连接远程主机或查询实时流量。分别核实谁在占用显存、推理请求计数有没有增长、设备分配给了谁。短时间内没有请求，仍需确认设备可用范围。详见[共享设备检查](references/backends.md)。

后两条命令查询离线资料。`device` 表示型号匹配，`vendor_only` 表示只找到同厂其他型号的资料。设计实验前还要查看 `entries` 和原始资料的适用范围。

## 一项优化值不值得保留

| 观察到的变化 | 决定是否保留前，先验证什么 |
| --- | --- |
| 批量增大后吞吐提升 | 固定后续 token 回放，交换槽位，核对 KV 缓存、递归状态与[专家选择](references/routes.md)，[定位第一处差异](references/numerics.md)。 |
| 框架升级后 tokens/s 更高 | 用[等量回放](references/benchmark.md)测引擎速度。允许自然结束时，再看每秒答对数、截断和 P95 延迟。 |
| PDF 处理变快 | 核对页码、图片顺序、表格单位和引用，[分别测量解析、OCR、视觉编码和生成耗时](references/multimodal.md)。 |
| 某个矩阵形状的算子变快 | [复测相邻形状](references/transfer.md)，记录退化场景并保留回退路径。确定版本后用[未参与调优的样本](references/holdout.md)验收。 |

仓库收录 **[37 条带适用条件的经验扩展](assets/extensions/)** 和 **[10 家厂商的 20 条国产加速卡公开资料](references/devices.md)**。[案例索引](references/public.md)包含 vLLM、SGLang 和 llama.cpp 的优化与退化记录。公开案例用于提出实验假设，项目实测另行报告。

## 有多少请求按时答对了？

这个例子无需模型或服务。命令里的时限仅供演示。

```bash
python3 inference_agent.py service-report --demo --first-ms 200 --total-ms 900 --gap-ms 300
```

5 条合成请求里，4 条成功返回，2 条符合延迟要求，只有 1 条还答对了并通过质量检查。[查看失败和未评分请求如何计入结果](references/service.md)。

若本机接口支持 `return_token_ids`，在两组 `probe` 或 `arrival` 命令中都加上 `--return-token-ids`。客户端会核对服务回传的输入 ID，报告每个输出 token 的平均交付时间（TPOT）和样本数。若所有 token 一次发完，TPOT 显示为缺失。[流式协议与计时方法](references/probe.md)

<details>
<summary><strong>更多离线命令和可选依赖</strong></summary>

```bash
python3 inference_agent.py check
python3 inference_agent.py start --demo
python3 inference_agent.py compare --demo
python3 inference_agent.py extensions --cases
python3 inference_agent.py profile-trace --demo
python3 inference_agent.py device-cases --hardware S4000 --plan --bottleneck attention --summary
python3 inference_agent.py media-report --demo
python3 inference_agent.py report --demo --lang en --out example.html
```

这些命令可离线试用项目识别、框架对照、公开案例复算、热点分析和图文验收。最后一条生成英文示例报告，移除 `--lang en` 可生成中文报告。完整用法见[命令行指南](inference_agent.md)。

文本 HTTP 采集需要 `aiohttp`，图片与 PDF 检查分别使用 `Pillow` 和 `PyMuPDF`，OCR 需要本机 Tesseract 及语言包。图文探针默认只在本地准备请求，显式添加 `--send` 才会把原图发给本机服务，发送前请核对目标地址。

</details>

## 贡献一个案例

能稳定复现的性能退化和提速同样值得记录。欢迎[提交 Issue](https://github.com/YuanjiFFF/llm-inference-optimizer/issues) 或[添加经验扩展](references/extensions.md)。请注明版本、硬件、精度、负载、基线、观察到的变化和回退条件。提交前移除凭据、内部地址、原始请求和私有运行记录。

<details>
<summary><strong>验证源码并重新生成单文件版</strong></summary>

先修改[脚本](scripts/)、[操作指南](references/)或[经验扩展](assets/extensions/)。使用尚不存在的输出文件名，核对生成结果并更新仓库中的发行文件后，再运行最后一项检查。

```bash
python3 -B scripts/self_check.py
python3 -B scripts/extensions.py --check
python3 -B scripts/portable.py build --out rebuilt.py
python3 -B rebuilt.py check
python3 -B rebuilt.py guide > rebuilt.md
```

流式测试用临时本机服务发送合成响应。缺少 `aiohttp` 时会跳过这部分测试。要单独测客户端 CPU 开销，可另跑[内存流式回放脚本](tests/bench_streaming.py)。

```bash
python3 -B -m unittest discover -s tests -v
```

</details>

[MIT 许可证](LICENSE) © 2026 YuanjiFFF
