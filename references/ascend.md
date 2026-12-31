# 昇腾上接入陌生框架与定位性能回退

适用范围为已确认使用昇腾的项目。先查本机版本，再选对应实现。自研框架可能直接调用 ACL、aclnn 或自定义算子，不能把 vLLM 的参数当成通用接口。

## 1. 确定正在运行的代码和设备

在测试实例所在容器中，使用可信的系统工具和目标框架的解释器。以下命令分别检查设备、当前环境和可用分析工具。只运行已安装的项，设备输出中的其他进程信息留在本地。

```bash
npu-smi info
python3 -B "$SKILL_DIR/scripts/environment_info.py"
command -v msprof
command -v msprof-analyze
```

- 核对给本任务分配的物理卡、容器逻辑卡和每个 rank 的实际绑定。记录型号、驱动、固件、CANN Toolkit、算子包、HCCL、框架和设备插件版本。PyTorch 路径再查 torch 与 torch_npu。CANN 8.5 的 Toolkit 和 ops 可在实际安装目录按 CPU 架构查 `ascend_toolkit_install.info` 和 `ascend_ops_install.info` 中的 version。其他版本按相应文档查。查不到留空。
- 从运行日志或隔离测试进程取模型类、加载器、算子动态库的实际路径和构建标识，与准备改动的源码对照。如果服务仍加载旧安装包，先修正测试实例的构建或启动路径。禁止因为怀疑版本不兼容就直接改全机环境。
- 为每项缺口记录“参考层 → 框架调用点 → NPU 实现 → 回退分支”。架构名未解析先补注册，加载时才失败查[分片和权重映射](porting.md)，仅 NPU 失败再隔离设备算子。保留第一处失败及其输入。

以自研框架的多卡 FFN 为例，从前向函数追到下投影，再追到设备分派、归约和下一层首次使用结果的位置。在归约前保存各卡同一有效行的部分和，离线按参考顺序合并，与归约后结果及未分片参考分开比较。部分和已偏离时查输入切片和激活。仅归约后异常时查通信组、数据类型、元素数、偏置、流事件和缓冲区复用。浮点归约顺序可能不同，按既定数值标准判断。

## 2. 从能启动到能交付

| 试验 | 最少证据 | 失败时下一步 |
|---|---|---|
| 可选占位权重 | 经过真实入口执行短输入和多步生成。服务需发实际请求 | 服务就绪但首请求失败，记录首个工作进程异常，优先看延迟初始化和首次编译 |
| 真权重，最小可行并行度 | 证明加载了预期快照，逐卡核实未加载或重复加载的键。相同 token 下比对参考分数、有效状态与续写 | 占位通过但真权重失败，先看分片偏移、打包布局、峰值内存及实际精度 |
| 真权重，目标配置 | 比对单请求、长短混批、缩批补位和换槽，要求服务时再核对流式输出及逐题质量 | 同输入退回框架已有的逐算子执行路径，逐项恢复图、融合与多卡，找到首次分歧 |

按实际适用项列出 ACL Graph、专家并行、图文处理、推测解码等。每项写明通过、失败、缺权重、未测或不适用，附请求和生效证据。图文任务至少覆盖纯文与图文各一条。项目禁用的功能保持关闭。只有占位或启动日志时，报告真实模型尚未验收。

## 3. 用证据区分四类瓶颈

优先复用同一轮的性能记录。需要补采时在获准的隔离实例中短时采集，记录请求、批次、步骤、rank 和流。正式计时关闭采集。PyTorch 路径用 Ascend PyTorch Profiler 追到算子调用点。原生路径可按本机 msprof 手册采 CANN 和设备时间线，动态附加前核实工作进程 PID 的命名空间、采集模式及每个 rank 的覆盖范围。单独的 API 进程通常没有设备执行记录。

对同次采集、全 rank 齐备且带通信数据的 `*_ascend_pt` 目录，先查已安装版本帮助。将 TRACE_ROOT 指向各卡目录共同的父目录，NEW_REPORT_DIR 指向本次新建的空目录。第二条会写出分析报告。原始 `PROF_*` 先按 msprof 流程解析，不直接混入下列输入。

```bash
msprof-analyze cluster --help
msprof-analyze cluster -d "${TRACE_ROOT:?}" -o "${NEW_REPORT_DIR:?}" -m communication_time
```

| 信号 | 最小区分实验 | 决策 |
|---|---|---|
| HCCL 等待长 | 按同一通信组、步骤、调用序号和字节数对齐，检查最晚到达的 rank 在通信前做什么。时钟未对齐时只比各卡本地间隔 | 若某卡计算慢，先查工作量偏斜。到达接近但传输慢，查拓扑与通信矩阵。缺细粒度数据不判链路异常 |
| 缩批后偶发长停顿 | 回放相同活跃数序列两遍，记录实际捕获档、回放、即时执行和编译事件 | 首次才慢优先查编译特化。每次都慢检查档位填充、回退和主机同步。区分图捕获与内核编译 |
| Prefill 填充多 | 固定有效行和矩阵形状，先只缩短通信，再单独改变计算行数 | 首 token 一致仍要查有效 KV、卷积和递归状态。任何未解释差异都恢复原实现 |
| 单算子长期占主导 | 固定芯片、精度、形状、步长、对齐、工作区及同步口径，比原实现和设备库路径。再评估 Ascend C 特化 | 复查尾块、空槽、越界保护及异步缓冲区寿命。仅对已验证条件分派，未知条件走原路径 |

如果要重叠计算与归约，先找不读取待归约数据且不会覆盖相关缓冲区的任务。时间线上量到的通信总长只能说明工作量。检查依赖方真正停等的区间，并验证改动后整步时间是否缩短。禁止只用通信时长求和估计可节省时间。

按[性能对照](optimization.md)复测完整服务。撤回无收益或引入回退的改动，重新验证原路，并记录重试条件。

## 可核对的一手资料

- [vLLM Ascend 模型接入](https://github.com/vllm-project/vllm-ascend/blob/main/.agents/skills/vllm-ascend-model-adapter/SKILL.md) · [CANN 8.5 版本查询](https://www.hiascend.com/doc_center/source/zh/canncommercial/850/softwareinst/instg/instg_0064.html)
- [服务性能采集](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/performance_and_debug/service_profiling_guide.html) · [多卡通信分析](https://github.com/Ascend/msprof-analyze/blob/master/docs/en/user_guide/cluster_analyse_instruct.md) · [算子测量](https://github.com/Ascend/msopprof/blob/master/docs/en/user_guide/msopprof_user_guide.md)
- [ACL Graph 捕获分档](https://docs.vllm.ai/projects/ascend/en/main/developer_guide/Design_Documents/ACL_Graph.html) · [缩批引发重复编译的实例](https://github.com/vllm-project/vllm-ascend/pull/16829)
