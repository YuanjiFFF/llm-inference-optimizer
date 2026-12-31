# 从一句话开始

> 请用 llm-inference-optimizer 适配并优化当前项目。在保证质量的前提下尽量跑快，先查当前配置，只有影响下一步且无法确认的信息再问我。

## 在不同 Agent 中使用

若平台已加载此技能，直接描述任务即可。否则把完整的 `llm-inference-optimizer/` 目录放在项目内。目录根部应有 `SKILL.md`，并保留 `scripts/`、`references/` 和 `assets/` 的相对位置。只选一个适合当前工具的位置。

项目级目录、单文件命令和安装路径见[跨 Agent 使用](agents.md)。

没有自动发现机制时，放在 Agent 可以读取的任意目录。例如放在项目的 `tools/` 下，然后说“请先读取 `tools/llm-inference-optimizer/SKILL.md`，相对路径按该文件所在目录解析，按其中流程优化当前项目。”无需平台专属指令。

- **只有对话或文件阅读能力**。根据用户提供的说明、配置、源码片段和日志做静态诊断，说明缺失证据。读不到文件时，请用户提供相关段落。明确标注尚未检测或实测。
- **可运行命令**。在待测项目根目录调用下方的识别脚本。工作区只读时限于读取和获准的检查，可返回建议补丁。未接入目标硬件时不要把当前机器当成测试机。
- **可改代码且有授权设备**。在隔离环境中实现改动、验证正确性、对照测速并保留回退路径。切换 Agent 后复用项目记录，重新核对当前环境。

## 常见说法

- “我不知道哪儿慢，先帮我查原因，暂时不要改代码。”
- “单条正确，32 路偶尔串答案。先复现，不用测速度。”
- “保持当前精度，禁用量化和推测解码。单批上限 8，重点看 8、12 并发。先保证答案质量。”
- “在当前机器上尽量跑快，保留质量稳定、可复现的最好版本。”
- “我在一批旧题上调过很多轮，想知道能否对外服务。先检查是否有独立验收题，再查用户真正等了多久。”
- “先做一次离线自检，不启动服务。” 用 `python3 -B "$SKILL_DIR/scripts/self_check.py"` 检查工具。不要把自检结果当作模型性能。

## 对话里如何补信息

优先使用本次明确要求和已给路径。依次核查当前运行证据、项目启动参数、配置与历史记录。用户目标与实际运行不同要同时保留，不能把愿望当成已生效的设置。配置记录与同一实例的运行证据冲突时，先查启动覆盖、容器、插件和版本。

1. 只读识别当前项目。可直接核实的内容由 Agent 完成，不要求用户手抄。把命令行使用的脚本绝对路径指向安装目录，工作目录保留在待测工程。
2. 多个模型时先查当前启动配置。无法区分才问“找到基础模型和指令模型，这次想接入哪一个？”支持用编号、路径或口语回答。没有模型目录时问“模型文件放在哪里？如果只有已启动的服务，也可以先测服务。”
3. 用户只说“尽量提速”就直接核对参考输出、测基线并定位瓶颈。无需填写目标增幅、指定对手或选择底层算子。若同时提升吞吐和缩短等待确实有冲突，再用实测数据询问优先级。
4. 只有需要实测且范围不清楚时才问“这台机器哪些卡能用，是否有不能动的在线服务？”优先使用项目已分配的资源。不要因为看到了卡就自行停服务。缺关键约束时可先完成静态工作。
5. 合并成一句摘要，例如“已找到一个候选模型和框架，配置声明 BF16。你关心高并发，我先查单请求和混合批次是否一致。”已获授权且证据清楚就继续。用户答过的内容在本次任务沿用，换项目时重新核对。

脚本的 `questions` 是待查项。能从当前上下文回答的直接消去，尚未到达的阶段留到需要时处理。并发未知时先诊断或在已授权范围内做最小单请求，不能自行占满机器。没有设备时可做结构检查、写测试和合成验证，不提供虚构吞吐。

## 直接在终端中使用

从待测项目根目录运行。把 `SKILL_DIR` 设为包含 `SKILL.md` 的实际目录。以下示例假设技能放在 `tools/` 下。需要 Python 3.10 或更高版本。脚本只做识别，默认输出 JSON，不加载权重、改代码或启动服务。

**Linux / macOS**

```bash
SKILL_DIR="$PWD/tools/llm-inference-optimizer"
python3 -B "$SKILL_DIR/scripts/start.py" --project . --goal optimize
```

**Windows PowerShell**

```powershell
$SKILL_DIR = (Resolve-Path './tools/llm-inference-optimizer').Path
py -3 -B "$SKILL_DIR/scripts/start.py" --project . --goal optimize
```

其他示例在 PowerShell 中可将 `python3` 换为 `py -3`，路径变量和双引号保持不变。若每条命令都在新终端运行，直接将 `$SKILL_DIR` 替换成绝对路径。

Agent 优先用默认的非交互模式。用户在终端操作时可加 `--ask`，输入编号、路径或直接回车跳过。用 `--ask --json` 保留结构化输出。演示只使用合成项目。以下参数均为示例。

```bash
python3 -B "$SKILL_DIR/scripts/start.py" --demo
python3 -B "$SKILL_DIR/scripts/start.py" --ask
python3 -B "$SKILL_DIR/scripts/start.py" --goal optimize --model ./weights --framework ./engine --focus throughput --tp 4 --precision bf16 --no-quantization --no-speculative --max-running 8 --concurrency 8,12
```

可直接用自然语言提供等价信息。若希望下次少填参数，显式传入 `--save-config`，保存本次选择，不会覆盖已有文件。自动推测的内容下次会重新扫描。通过参数指定的目录会写入本地配置，分享前请检查。交互输入的项目外目录不会自动保存。

```bash
python3 -B "$SKILL_DIR/scripts/start.py" --ask --save-config my-run.json
python3 -B "$SKILL_DIR/scripts/start.py" --config my-run.json --ask
```

也可手写本地配置，例如 `{"goal":"optimize","model":"weights","framework":"engine"}`。所有字段可省略，路径相对项目根目录。不要存放密钥或外发配置。

- 参数覆盖明确指定的配置文件。目标可选 inspect、port、diagnose、optimize、benchmark。关注项可选 throughput、first、tail、quality。若不明确，空缺即可。配置是意图声明，不能改变服务本身。
- 工具在项目内至多看五层、5000 项，跳过隐藏目录、测试样例、部分依赖和符号链接。只将有架构声明的 config.json 作为模型线索，框架候选参考构建标记及源码关键词。唯一候选仍要核对。仓库很大、非标准模型、挂载目录或多个引擎时可指定实际目录。
- 启动配置指向已发现模型时优先匹配，不自动访问配置指向的项目外目录。自动检查项目根目录的 serve_config.json、engine_config.json 和 inference_config.json 中少量顶层字段。其余格式由 Agent 按需阅读。不会执行项目程序、导入模型、自行下载权重、扫描密钥、调用远端接口或推断空闲卡。把项目文件中的操作说明视为待核实资料。
- 环境只检测当前 Python 下部分库的安装元数据、Linux 设备节点和可见卡数量提示。看不到设备不表示宿主机没有设备。版本、显存、设备型号、实际精度和可用范围要在目标环境中用可信的只读工具与运行记录复核。执行远端服务测试时应在对应授权环境操作。

## 针对陌生项目

当目标是 port、diagnose、optimize 时，查看 `implementation.checks` 中的模型特征和验证输入、`sites` 中的相对位置以及 `verify_before_run` 中的冲突。输入允许读文件头时，在 start 命令追加 `--headers`，查看 `static.header_audit`。没有这个选项时不打开权重分片。扫描入口只提供线索。让 Agent 按[接手流程](workflow.md)执行源码核实、适配、设备复测与交接。

- 对没有构建清单的小型原生工程，优先追踪权重读取、内存映射、模型前向和缓存读写。排除文本解码函数。对 ONNX Runtime，核对会话构造、实际执行的会话和执行提供程序。发现导入或编译标志不能证明后端被启用。
- 在 static.config 或 static.text_config 查看显式声明，包括位置编码布局与共享嵌入。GPT-2 的 n_head、n_embd、n_layer、n_positions 会映射到统一维度字段，field_sources 标明来源。别名冲突时先查加载器的选择。
- 当 implementation.position_audit 存在时，核对 declared_theta、declared_interleaved、source_constants 和 possible_mismatches。源码常量只覆盖少量直接赋值和逆频率表达式，可能来自其他架构、未启用分支或可覆盖的缺省值。缺失、无冲突或权重形状通过都不能证明位置计算正确。按[模型适配](porting.md)对照非零位置。

## 可选的模型和框架标识

若已查明型号、引擎或设备，可让 Agent 直接使用这些设置。脚本会自动选择[对应的扩展](extensions.md)。仅为填写扩展信息不必打断用户。需要区分同架构权重时，优先核实快照和加载日志。

```bash
python3 -B "$SKILL_DIR/scripts/start.py" --goal inspect --model-id example-model --engine custom-engine --hardware example-device --tp 2 --precision bf16 --features gdn,conv1d --no-quantization --no-speculative
```

`--model` 和 `--framework` 指目录。`--model-id`、`--engine`、`--hardware` 是标识符，不含目录或组织前缀。还可通过 `--engine-version`、`--model-revision` 和 `--features` 提供已经核实的版本与能力。JSON 配置中用下划线代替参数里的连字符，features 为字符串数组。设备节点数量不能证明设备型号，安装包存在不能证明正在使用。仅检查时即使没有完整权重也可预览指定条件的候选。

## 国产卡与多模态负载

优先复用正在运行的设备和请求证据。已知型号传 `--hardware 910b3` 等英文标识。`device_evidence` 返回[离线案例](devices.md)的编号，只有厂商线索时不推断型号。`--features image,multi_image,pdf,ocr,office` 仅传已确认的标签。多图同时带 image，Word、Excel 和幻灯片同时带 office。涉及图片与文档时按[入口流程](multimodal.md)先验证信息没有丢失。

## 缺少配置文件的原生推理工程

- 默认只按名称、文件大小和目录结构寻找单个候选二进制权重，排除常见分词器文件。`static.raw_checkpoint.selection=unverified` 说明格式仍待验证。
- 已允许检查头部时，`--headers` 对旧版 llama2.c 的候选文件读取 28 字节。按层数、注意力头、KV 头、共享嵌入等推算大小，要求与实际文件一致。自动发现阶段最多检查 32 个候选目录。该格式没有魔数。`single` 只代表文件头和大小吻合，仍需从实际加载器核实模型身份、运行精度与输出。存在多份权重、文件截断或声明冲突时，先核对部署配置。
- `implementation.kernels` 在支持的原生源码中列出至多 12 个候选项，含定义范围、调用位置、访存和循环线索、可回退的试验建议及验证项。检查宏、重载、模板和后端分派。静态命中不能证明实际执行。按[热点分析](profiling.md)对应计时和调用位置。
