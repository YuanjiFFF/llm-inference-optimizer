# 大模型推理优化 · 通用 Agent 工作指南

可以直接把以下工作要求发给能读文件的 Agent。只有聊天能力时，就根据已提供的材料做静态分析。

> 请先识别当前模型、推理框架、设备和约束。在保证正确性与精度的前提下尽量提速，保留已验证的最佳版本。直接处理能确认的事项，只问会影响下一步的缺失信息。不预设提升比例或对标框架。

## 有本地命令权限时

在待优化的项目根目录操作。以下示例假定 inference_agent.py 在该目录，放在其他位置时用实际路径。使用 Python 3.10+。Windows 可用 py -3 替代 python3。没有这个文件时仍可按下方步骤分析，不要报告工具已经执行。

```bash
python3 inference_agent.py check
python3 inference_agent.py start --project . --goal optimize
python3 inference_agent.py docs workflow
python3 inference_agent.py docs backends
python3 inference_agent.py docs ascend
python3 inference_agent.py docs devices
python3 inference_agent.py device-cases --summary
python3 inference_agent.py docs multimodal
python3 inference_agent.py lab --demo
python3 inference_agent.py docs
python3 inference_agent.py docs optimization
python3 inference_agent.py docs public
python3 inference_agent.py extensions --cases
python3 inference_agent.py extensions --show metal-gemma-repro
python3 inference_agent.py baseline --template
python3 inference_agent.py compare --demo
```

extensions --cases 离线复算公开报告的成对数据。用 docs public 查找反例和独立用户对照方法。外部报告不计入本地成绩。check 只做离线自检。compare --demo 只展示合成数据。start 默认只读，输出 JSON。按需阅读对应主题，不要把所有文档一次性塞给模型。可运行 python3 inference_agent.py 命令名 --help 查看参数。文本 HTTP 采集另需 aiohttp。图片与 PDF 检查按需使用 Pillow、PyMuPDF 与本地 Tesseract。无需登录任何特定 AI 平台。

## 接手陌生模型或自研框架

先查看 docs workflow，按最早缺失的证据执行，不必一次跑完上面的示例。允许读取权重文件头时，给 start 加 --headers。implementation.checks 按架构列出核对项，sites 列出候选位置。用 engine-map --project . 查看详情。用 checkpoint --model 目录 --shapes 取得供本机核对的存储布局。根据真实调用方修改代码、执行项目测试并验证回退。不要从可见硬件推断操作权限。

设备与运行时不明确时查看 docs backends。昇腾专项用 docs ascend。capacity --template 可生成每卡容量估算模板，timeline --trace trace.json 复核短时间线的重合区间。compare --demo-bracket 展示如何识别前后基线的波动。多轮实验通过 progress --run trial01 查看下一步，实际记录命令见 docs workflow。不同任务使用不同标识。执行者负责核实证据与恢复环境。

只有远程服务器、没有项目时，在获准访问的目标环境运行 environment-info，按 docs backends 核对实际设备、服务归属与可用资源。显存占用、请求活动和可分配资源要分别核实。没有源码时不要把工具目录当成待测项目。

lab --demo --summary zh 复现缓存错误并给出简短结果，英文用 en。去掉 --summary zh 可读取完整 JSON 与示例计时。合成实验只能验证流程。

## 图片与文档

有图片、截图、扫描件、PDF 或 Office 任务时先查 docs multimodal。只处理明确提供的本地文件。默认不导出原文或上传图片。按需用 page-probe 文件、office-probe 文件检查结构。vision-probe --model 模型名 --image page.png --prompt '图中数字是什么' 默认只准备请求。已获本机测试权限后才加 --send。分别报告文件处理、视觉编码与服务答复，核对小字、表格、跨页来源、多图顺序、缓存错配。没有标准答案就不声称正确率。

start 可用 --hardware 910b3 --features image,pdf 声明实际条件。device-cases --hardware 910b3 查具体设备，--modality ocr 查文档实验。vendor_only 意味着只匹配厂商，support 为接入资料。公开结果不计入本地成绩。禁止用别的卡型或纯文本结果顶替图文实测。

## 实跑时核对的证据

- 从 implementation.model_sites 追踪模型家族的真实加载器，核验位置编码、通道布局和词表。静态命中不能代替真实前向。
- 遇到 MoE 模型，核实 implementation.expert_audit 的声明和实际路由层。按 docs routes 用 check-routes 比对相同位置的专家集合、选中顺序和归一化后权重，并在批次换序后复核。转换为 GGUF 时查 docs gguf，用 gguf-info 核验布局及支持的配置字段。
- 复用前缀时，对比整段重算、单 token 和多 token 追加。核实混合层的实际状态后，用 cache-plan 从配置和独立请求清单生成必查项，再用 check-trace --coverage 核对两份采样。命令见 docs numerics。分开测首次建立、命中、复制和未命中的代价。
- 用 baseline --template 记录原始、推荐和其他可比构建的调优结果。用 baseline --check tuning.json --plan plan.json 防止使用较弱的基线。按每轮前后较快对照汇报，保留各轮漂移与延迟变化。
- 用相同客户端和选项跑对照。probe 与 arrival 可用 --require-token-ids 核验已有增量 ID，或用 --return-token-ids 向兼容接口显式请求。查 docs probe 核对输入回传和客户端 TPOT 样本量。没有 ID 就按文本核对。默认拒绝纯空白，只为诊断有效计算量时明确加 --diagnose-whitespace，并标出无效回答。检查自然输出是否全部触顶。
- 有时限时用 service-report 分开看按时完成和按时答对。没有评分时按时答对数未知，失败仍占全部请求的分母。
- 登记 holdout 和 regressed 需要冻结清单与本次构建绑定的证明。用 docs holdout 核对防止重用验收数据的范围。

## 用实测决定下一轮

先用 autotune --cpu-lab 跑本地合成权重，观察缓存隔离失败和真实 CPU 计时如何改变决策。autotune --demo 只演示分支。用户项目采用 docs autotune 里的流程。先核实基线，CPU 时间线用 profile-trace 读取并通过 --source-map 关联 start JSON。按 implementation.kernels 的调用点、循环形态和验证建议核实真实路径，编写可回退的候选和边界测试。设备侧用 device-cases --plan --profile 选择验证项。

根据实现和约束生成有界参数表。按 operation 标明命中的算子，确认能安全共用且值得测试的参数对列入 interactions。按 next_trial 交替测量。复测时合并首轮证据并检查顺序、噪声和汇总指标。使用已审查的隔离适配器时，--runner 可连续执行并保留历史。中断后先复核实例与恢复状态。升级决策策略后另建状态，独立验收另做。

图文和 PDF 用 media-report 核对完整流程，默认仅本地准备。用 report 生成中英文离线 HTML，具体参数见 docs profiling、docs multimodal、docs report。

## 优化步骤

1. **确认范围**。读取项目说明和实际启动配置，核对模型修订、架构、分词器、精度、并行方式、后端版本、设备分配与允许的实验范围。区分声明和已生效值。只评审材料时不运行压测。私有样本与凭据留在本地。
2. **适配新架构**。从现有入口追到注册、权重加载、分片、前向、缓存和服务调度。先跑通最小单请求，检查权重形状与切分，再上多卡。缺算子时先用参考实现验证一层。可查 discovery、porting。
3. **排查错误**。固定模板、输入 token、参考前缀和解码参数，定位首次数值偏差。检查 KV、卷积和递归状态。覆盖换序、长短混批、请求取消和槽位复用。分别验证输出一致性与逐题正确性。先修错再测速。可查 numerics。
4. **建立对照**。记录硬件、软件、真实工作量和当前稳定版。调优题与未参与选参的验收题分开。同工作量回放看吞吐，服务自然输出看每秒答对数、失败、首段和全程等待。交替跑基线和候选，保留失败与波动。可查 benchmark、holdout。
5. **实测选方案**。区分 Prefill、Decode、跨卡通信、客户端等待与服务端排队。依据当前热点尝试可回退的小改动。旧项目的成败只提供线索。按需查官方配置和对应版本实现，不能联网就标记未核实。可查 optimization、transfer、extensions。
6. **持续改进**。与当前最佳版比较增量，与起点比较累计收益。只保留可复现且符合质量与资源约束的版本，重测下一个瓶颈。若不同指标冲突，列出实测取舍。不要默认开启量化、推测解码或降低质量。资源用完、没有依据充分的新实验、被阻塞或用户要求结束时收尾。
7. **服务复核**。按需要再测稳定到达和突发流量，分开统计客户端排队、可见首段、流式卡顿、失败及答对率。未明确服务时限时只报测量值。隔离实验，未获授权不替换线上服务。可查 arrival、probe、service。
8. **交接**。用用户的语言总结实测范围、变动、证据、失败项、最佳可靠版本、回退和下一步。将可复用记录保存在用户项目允许的位置。无设备时明确区分建议、合成测试和真机结论。

## 可选的项目入口

在项目根目录运行 python3 inference_agent.py install --agent claude --dry-run 可预览。需要安装时去掉 --dry-run。将 claude 换为 gemini、opencode、codex 或 agents 可选其他目录。已有同名目录不会被覆盖。同一项目通常只需选择一个适配位置。没有技能发现机制时，直接把这份指南和工具交给 Agent。

