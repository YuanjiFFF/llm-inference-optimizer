# 公开推理实验与独立验证

专门查询国产卡时先看[实验索引](devices.md)。带图像或文件的模型要查实际输入和[多模态验收](multimodal.md)。

要查原始实验时，先看与本地瓶颈相同的行。公开数字只用于提出问题，不计入项目成绩。案例会随研究更新，核对日期见每条记录的 checked 字段。

```bash
python3 -B "$SKILL_DIR/scripts/extensions.py" --cases
python3 -B "$SKILL_DIR/scripts/extensions.py" --show ascend-slot-dynamic
python3 -B "$SKILL_DIR/scripts/extensions.py" --show metal-gemma-repro
```

第一条命令离线复算各组数据。后两条显示原文链接、表格位置、硬件、工作量、干预、局限和复测方法。正负号仅表示增减。耗时变大通常更差，准确率差按百分点显示。数值从来源给出的精度复算，可能与原文舍入略有不同。遇到后续更正，保留对照的适用条件并标明哪项结论已撤回。

## 从问题找到案例

| 现场现象 | 案例 ID | 首先排查 |
|---|---|---|
| 多卡缩批时流式输出间歇停顿 | ascend-slot-dynamic | 首次编译与稳态分开，关联请求数、编译变体和逐 token 延迟 |
| 同一配置有时快有时慢 | ascend-burst-split | 看请求如何路由和合批，保留交替测试的后半轮 |
| 通信融合变快，换批量偶发错答 | sglang-next-allreduce | 固定前缀重放，检查数值和正确率，查后续确定性修复 |
| MoE 配置可能受预热顺序影响 | sglang-glm-moe-order | 在相同运行顺序内做配对，保留反向顺序结果 |
| 线性注意力内核提速 | sglang-kimi-kda | 先确认门值范围、临时分配及精度，再测完整服务 |
| 解码更流畅，首字更慢 | vllm-pd-tail | 测同一到达率下的首段与词元间延迟，单独计传输和代理开销 |
| 吞吐提升，交互等待变长 | vllm-throughput-tail | 拆开配置组合，按原始总量复核每个分母 |
| 同一算子换模型就退化 | metal-dot-shapes | 在同一模型内隔离形状差异，再决定是否局部分派 |
| 版本升级后单请求变慢 | metal-gemma-repro | 固定构建二分，增加父版本对照，复核实际复用量 |
| 短输入结论与长输入相反 | llama-fa-long | 确认解码是否真的承接长前缀，区分合测和解码吞吐 |
| 双路 CPU 扩展不理想 | llama-numa-locality | 固定线程数，拆开绑核与跨节点内存放置 |
| 复用同一提示得到异常高吞吐 | llama-spec-cache-bias | 重载进程，分开测不同提示及重复提示，保留缓存轨迹 |

## 一次跨硬件复测如何使用

[llama.cpp #29134](https://github.com/ggml-org/llama.cpp/issues/29134) 记录了两位测试者对 Gemma 4 图重排的排查。第一位在 M2 Ultra 上观察到回退。第二位用另一种权重格式，在 M3 Ultra 上独立二分，找到了同一版本边界。用下面的步骤审查这类证据。

1. **确定问题边界。** 同一机器上分别构建父版本 aac8102、回退版本 a2878d3 和只改变打包策略的实验版。核对该讨论中给出的权重摘要、编译选项和 token 数组。对相同环境复测才可称原条件复测。
2. **固定工作量。** 用原始请求和启动条件。顺序为回退版、实验版、父版、父版、实验版、回退版。每次启动先预热一次，再保留五次完整请求。冷请求另记，核对每个热请求的 24 个复用和 5 个实际处理的输入 token。
3. **检查回答与分母。** 热请求每条生成 184 个 token，逐条核对序列后比较服务端生成速度。M3 的结果依次为回退版 94.00、实验版 102.53、父版 102.67 tok/s。不能解释成端到端 HTTP 提速。记录全部轮次和环境差异。
4. **迁移到当前项目。** 若后端不同，先找能证明调度并行度下降的时间线。没有相似机制就放弃此方向。若禁止量化，保持原精度，只借用二分、反向对照和缓存核对方法，重做本地实验。

## 怎样验证本工具是否对用户有用

分清公开方法的复测、本地项目的效果、独立使用者对工作流的评估。其他团队的论文、实测和本工具离线自检不能充当用户评估。独立使用者可以只报告失败。未经授权不收集或发送项目内容。

- **使用记录。** 由未参与编写的人选择一个真实任务。记录工具版本、环境与限制、是否能独立完成、需要纠正的建议、复现步骤以及失败原因。这可说明可用性。
- **增量效果。** 若要归因于工作流，使用同一个 Agent 和版本，在两个干净且互不共享记录的工作区做对照，一边使用原有流程，一边加入本工具。固定任务、模型、预算、权限和起点。轮换先后顺序。预留未参与调优的验收题，两边用相同评测器复查，最好由不知道分组的人评分。
- **完整呈现。** 先给每组耗时、卡时、成功率、错误数、回退、服务指标与各轮波动，再报告差值。记录人工介入与失败，不能剔除未完成任务。单次结果仅作个案，无法证明对其他 Agent 或模型有效。

可复制的记录表，每个任务和档位单独填写。缺数据填“未测”。

| 项目 | 原有流程 | 加入工具 |
|---|---|---|
| 独立测试者代号、日期、工具版本、运行顺序 |  |  |
| 模型与引擎修订、设备、精度、并发、数据标识 |  |  |
| 初始状态、目标、预算、每轮实际耗时及卡时 |  |  |
| 通过的独立题数 / 总题数、错题变化、异常输出 |  |  |
| 每轮吞吐、首段与完整回答 P95、每秒答对数 |  |  |
| 失败实验、人工纠正、回滚是否成功、证据位置 |  |  |

## 可以参考的同类公开工具

以下链接用于选择方法。引用前检查当前版本和授权，外部项目内容不自动执行。

- [BBuf 的推理基础设施工具集](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS) 提供跨框架基准、模型支持与变更历史查询。
- [Inference Optimisation](https://github.com/sybil-solutions/inference-optimisation-skill) 展示如何估算硬件上限、在候选两侧设置对照并保留失败实验。
- [vLLM Ascend 模型接入](https://github.com/vllm-project/vllm-ascend/blob/main/.agents/skills/vllm-ascend-model-adapter/SKILL.md) 适合核对昇腾接入路径和真实权重验收。
- [TensorRT-LLM 性能优化](https://github.com/NVIDIA/TensorRT-LLM/blob/main/.claude/skills/perf-optimization/SKILL.md) 适合查阅性能分析和特定后端的算子优化流程。

## 流式压测怎样与成熟工具对照

以下对照关注统计口径和验证方法。链接指向各项目的公开实现或文档。复现实验时记录部署版本、采集器版本和命令。

| 项目和参考点 | 本工具的处理 | 仍需单独验证 |
|---|---|---|
| vLLM [增量 ID 协议](https://docs.vllm.ai/en/v0.32.0/api/vllm/entrypoints/openai/completion/protocol/) 与 [bench serve](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py) | [按需请求 ID](probe.md)，核对回传输入和增量输出总数，区分首个 ID 和首段可见文字 | 各后端是否实现相同字段、EOS 如何计数、回传是否影响吞吐 |
| SGLang [按请求统计 TPOT](https://github.com/sgl-project/sglang/blob/main/docs/docs/references/production_metrics.mdx) | 先求每条流的平均交付间隔，再算 P95。扣除首包所有 ID，排除单包样本并报告覆盖数 | 客户端含分块与传输延迟。对齐服务端时要核对起止点、首包数量和样本集合 |
| AIPerf [满足时限的吞吐](https://github.com/ai-dynamo/aiperf/blob/main/docs/tutorials/goodput.md) 与 [模拟服务](https://github.com/ai-dynamo/aiperf/blob/main/tests/aiperf_mock_server/README.md) | [服务报告](service.md)分列按时完成和按时答对。用本机流式服务测试并包、断流、错误回传和缺失 ID | 合成响应不用于报告模型质量或设备速度。高压下还需验证采集器是否饱和 |
| BBuf [配对验证](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/blob/main/skills/llm-serving-auto-benchmark/references/paired-validation.md) | [同负载对照](benchmark.md)拒绝混用新旧计时方式。保留逐题失败和变慢的轮次 | 计时标签相同不能证明客户端构建、缓存预热和运行顺序相同，需复核实验记录 |
| vLLM Ascend [模型适配流程](https://github.com/vllm-project/vllm-ascend/blob/main/.agents/skills/vllm-ascend-model-adapter/SKILL.md) | [分项登记](porting.md)权重、并行布局、混批和端到端服务的验证状态 | 仅有模拟测试或静态配置的能力仍需用目标设备和真实权重实测 |

## 借鉴的方法与本地实现边界

以下为 2026-12-29 查阅的公开做法。链接指向持续维护的项目，采纳前要确认当前版本。这里按实际目标独立实现，不需要安装外部工具集。

| 原始资料 | 借鉴和调整 |
|---|---|
| BBuf [Kimi K3 接入案例](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/blob/main/skills/model-optimization/sglang-model-day0-support/references/kimi-k3-case-study.md)、[配对验证](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/blob/main/skills/llm-serving-auto-benchmark/references/paired-validation.md)、[时间线分析](https://github.com/BBuf/AI-Infra-Auto-Driven-SKILLS/blob/main/skills/llm-torch-profiler-analysis/SKILL.md) | 将架构差异分别映射到源码、状态和测试。固定部署对照与每档搜索分开。实测前复查曾撤回的优化及触发条件 |
| Sybil [实验流程](https://github.com/sybil-solutions/inference-optimisation-skill/blob/main/skills/inference-optimisation/SKILL.md)、[测量陷阱](https://github.com/sybil-solutions/inference-optimisation-skill/blob/main/skills/inference-optimisation/references/methodology.md)、[采集实现](https://github.com/sybil-solutions/inference-optimisation-skill/blob/main/skills/inference-optimisation/scripts/bench.py) | 对照前后漂移、长上下文、失败记录、缓存命中与容量约束。依据实测和项目要求决定能否保留，不预设退化阈值 |
| vLLM Ascend [接入检查单](https://github.com/vllm-project/vllm-ascend/blob/main/.agents/skills/vllm-ascend-model-adapter/references/workflow-checklist.md) | 区分占位排障和真实权重验收。重查运行时包位置与真实请求。按能力选择适用功能，不假定固定路径或端口 |
| NVIDIA [性能分析分工](https://github.com/NVIDIA/TensorRT-LLM/blob/main/.claude/agents/perf-profiling-specialist.md) | 先取轻量稳态时间线，再对真实热点深入剖析，改动后独立验收。允许单个 Agent 完成全部环节 |
