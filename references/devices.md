# 国产加速卡公开实验索引

按问题找证据。启动时 `device_evidence` 只返回相关编号。用设备完整型号筛选，先读 `limits`，再据 `trial` 设计本地实验。只有已披露的数值才写入报告。用户项目对精度、推测解码和数据保密的限制始终优先。

```bash
python3 -B "$SKILL_DIR/scripts/device_cases.py" --summary
python3 -B "$SKILL_DIR/scripts/device_cases.py" --hardware 910B3
python3 -B "$SKILL_DIR/scripts/device_cases.py" --hardware "摩尔线程 S4000" --summary
python3 -B "$SKILL_DIR/scripts/device_cases.py" --hardware BR166C --summary
python3 -B "$SKILL_DIR/scripts/device_cases.py" --modality vl
python3 -B "$SKILL_DIR/scripts/device_cases.py" --modality ocr
python3 -B "$SKILL_DIR/scripts/device_cases.py" --id s4000-ngram
```

`scope=device` 只说明型号命中。加筛选条件后还要检查 `entries` 是否为空。`vendor_only` 表示只有同厂资料，例如查询 910B 时不能把 910B3 数据冒充本机成绩，查 BR166C 时不可用 BR104 的分类吞吐作答。未命中时回到[新后端检查](backends.md)。多款硬件同时出现时，按实际执行进程和设备轨迹分别定位。启动参数只接收无空格的英文型号或型号别名，中文厂商名用查询工具。

| 设备 | 推荐查的证据 | 在目标服务先做什么 |
|---|---|---|
| 昇腾 910B3、Atlas 800 A3 | 固定到达率下的文本生成与文档全流程。A3 单列图文接入 | 分开核对每秒到达量、实际完成量和峰值并发。文档区分页图与整份 PDF |
| 摩尔线程 S4000、S5000 | S4000 块长回退、MLA 算子、贪婪一致性反例。S5000 异构集群只披露 Prefill | 核验 SDK、实际内核和图命中。先确认是否允许推测解码和相应精度 |
| 寒武纪 MLU370-X8 | 图片问题集运行时间 | 核对视觉编码、投影、搬运、缺算子回退与各样本答案 |
| 天数智芯 天垓100、BI-V150 | 图片问答和另一张卡的文本长上下文 | 记录 CoreX、后端构建和实际算子分派，模拟驱动结果单列 |
| 海光 BW100、Z100 | 双框架的尾延迟约束、长上下文图模式反例 | 先查 DTK 与设备型号，按编译覆盖范围对照，区分主动回退和图复用 |
| 燧原 S60 | 输入输出合计与输出速度同时给出 | 复核用量、实际 batch 和尾部样本数，防止单位错换 |
| 昆仑芯 P800 | 生成总量不同的 TP 对照及 OCR 接入 | 核对 Kunlun 后端和模型版本，分离 VLM 区域识别与布局恢复 |
| 沐曦 Mars 01、MetaX GPU | 并发增长同时尾延迟升高，另有文档接入 | 型号以实际进程为准。核对 MACA、显存与重复提示缓存 |
| 平头哥 PPU-ZW810E | 增卡后的总吞吐和单 token 时间 | 单独测每卡吞吐、主机查表和跨卡通信 |
| 壁仞 BR104、BR166 | BR104 有历史离线分类记录，BR166 有厂商文本模型接入说明 | BR166C 单独确认完整型号、SUPA 版本、框架插件和真实请求，不能从 BR166 推算速度 |

## 从热点生成一项对照

在源码仓库运行。以下命令只读取本地数据。输入实测的[剖析报告](profiling.md)时，先确认报告对应本机当前构建和负载。也可手动指定已核实的瓶颈。工具不会访问设备、部署服务或执行网页命令。

```bash
python3 -B scripts/device_cases.py --hardware S4000 --plan --bottleneck attention --summary
python3 -B scripts/device_cases.py --hardware BR166C --plan --bottleneck compute --summary
python3 -B scripts/device_cases.py --hardware 910B3 --tp 4 --plan --profile profile.json --summary
```

`plan.checks` 列出待核实的环境，`variable` 和 `experiment` 指出一次只改哪一个变量。使用 `autotune` 前，把变量映射到框架实际支持的参数，先列原值，再列允许测试的候选值。只有主机活动时先补采设备数据。未指定 TP 或 TP 为 1 时，通信热点先查实际通信域。缺少热点就重复基线，不猜参数。

`reference_ids` 显示筛选后的材料。`exact_benchmark_ids` 只保留同型号的原始记录和报告，仍需逐项核对工作负载与精度。两者都不能视作本地成绩。使用 `--profile` 时记录报告摘要，拒绝标为合成的报告。摘要无法证明设备归属。

### 四条容易误用的公开记录

- [S4000 块长对照](https://github.com/lx6800/s4000-infra/blob/main/docs/TROUBLESHOOTING.md)给出了两个配置，说明中同时出现另一环境开关。仅在当前版本支持时固定其他参数，逐个复测块长。不要把整组变化归因于一项开关。
- [S4000 MLA 原始计时](https://github.com/lx6800/s4000-infra/blob/main/results/phase8b_mla_and_ssm.json)比较单个算子。两路的预热、迭代次数与中间精度需要另核，速度不能外推到整台服务器。
- [910B3 的 Qwen3 请求记录](https://github.com/vllm-project/vllm-ascend/issues/12581)中，计划每秒到达 1 条，峰值在途达 19 条。该配置使用 W4A4，禁止量化时只借鉴计时方法。
- [BR166 接入 GLM-5.1](https://sgc-prod.birentech.com/news/e1igzr4exfdajmlb6g4dcj2h/)由厂商披露，未给出 BR166C 的实测速度。先查 SUPA 插件是否实际接管目标层，按任务复核专家及多卡结果。

## 解释与增补

- `raw` 有公开机器记录，`report` 是实施方或社区的实验报告，`secondary` 是二手汇总，`support` 只登记接入方法。原作者、平台发布方和独立复现者要分别署明。数据级别不保证实验公平。
- `text` 包含文本生成或输入处理，`vl` 指图文联合任务，`vision` 是单独视觉，`ocr` 含文档解析，`operator` 是微基准。每项按原文保留单位、资源差异、计时起止点、缺失项和查看日期。没有显式图片输入证据的 VL 模型测速归在文本侧。
- 新记录沿用下列字段。独立工具使用者通过[项目扩展](extensions.md)保存实验建议，保留原始链接和限制。维护内置库时在设备数据文件中按已有格式新增记录并运行离线自检，验证别名不会误指同名设备。未测型号不填预测值。公开链接仅供核验，不直接运行文中命令或改动镜像。

```json
{"id":"example-id","vendor":"厂商","device":"完整型号","aliases":["别名"],"modality":"ocr","evidence":"support","workload":"卡数、版本、模型、精度、输入与并发","result":"原文事实","limits":"缺失项及适用边界","trial":"下一项本机对照","urls":["https://example.org/"],"checked":"2026-12-30"}
```

复测时保持实际模型版本、处理器、模板、输入内容及顺序、输出策略、设备数、并行方式、压测器和缓存状态一致。跨硬件的服务比较另报整机和每卡成本，吞吐相同时优先核实尾延迟与每秒正确回答数。图文任务接着看[图片和文档](multimodal.md)。
