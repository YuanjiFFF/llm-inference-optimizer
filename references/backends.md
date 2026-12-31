# 国产硬件与新后端

按型号和输入类型查询[国产卡实验](devices.md)。同厂商的其他型号只可参考方法。图像模型另查[文档与图片](multimodal.md)。

## 只有一台服务器时

先区分运行 Agent 的电脑、目标主机和服务容器。在获准使用的目标环境执行下面的命令。若目标机器没有本工具，可先复核已获准查看的环境和监控摘要。

```bash
python3 -B "$SKILL_DIR/scripts/environment_info.py"
```

命令只读当前 Python 环境可见的软件包、部分设备节点和可见性设置。它不连接远程主机，不请求服务，不测流量。输出中的 `device_availability=not_checked` 表示尚未核实可用性。缺少节点或插件时，先查设备映射、账号权限及容器环境，不能据此断定没有卡。

| 分开核实 | 看什么 | 容易误判的地方 |
| --- | --- | --- |
| 显存与资源归属 | 对齐卡号、进程、容器及调度分配，记录可用显存和采样窗口 | 模型权重和预留缓存可长期驻留。进程数也不一定等于服务数 |
| 推理活动 | 优先读取已有监控，按实例核对运行、排队、完成请求数及输入输出 token 增量 | 健康检查、模型列表和监控查询单独计数。计数器重置、实例重启或采样缺口会影响结论 |
| 可用范围 | 核对已分配设备、可用时段、共享约束和回退安排 | 即使观察时段内未见推理请求，也不能据此停止服务或认定可以独占 |

只有历史流量时标明统计窗口和覆盖的接口。只保留脱敏汇总，不采集请求正文或密钥。对有明确使用范围的空闲资源，先验证最小请求，再逐级扩大负载。资源不足时，先做离线对照、准备样本和回退步骤。只在缺失的资源安排阻塞实测时向用户确认。不要对未纳入测试的服务发流量。

若准备复用已有服务，先核对实际模型版本、推测解码、上下文上限、批量、前缀缓存和运行镜像。两套服务即使用同一份权重，也要解释配置差异再比较。客户端并发与实际执行批量分开记录。

## 先确认实际执行路径

包名与可见设备只用于缩小范围。按“目标进程加载的设备插件 → 实际分配的逻辑卡与物理卡 → 小请求的设备时间线”核实。没有相应插件的原生引擎，沿动态库、运行时初始化、流、内存管理、集合通信和算子分派定位。不得把 CUDA 兼容接口或 HIP 字样独立作为厂商证据。

| 平台线索 | 优先核对 | 最小验证 |
|---|---|---|
| [昇腾](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/performance_and_debug/service_profiling_guide.html) | CANN、算子包、HCCL、torch_npu 或原生 ACL | 走[专项流程](ascend.md)，对齐同一层归约前后、缩批编译与真实设备分派 |
| [摩尔线程](https://github.com/MooreThreads/torch_musa) | torch_musa 与运行时版本 | 依据[适配版 profiler](https://docs.mthreads.com/torchmusa/torchmusa-doc-online/optimization/)核对导入顺序、self_musa_time_total 和设备事件 |
| [寒武纪](https://github.com/Cambricon/torch_mlu) | torch_mlu、对应 PyTorch、CNToolkit、CNNL 与 CNCL | 先在 MLU 上核实单层算子、数据传输和回退，再测通信 |
| [壁仞](https://github.com/BIRENSUPA/torch-supa/blob/main/README.md) | 匹配芯片代际、SUPA SDK 与 torch_supa | 查[设备注册](https://github.com/BIRENSUPA/sglang-supa)及选卡，再测离线生成。不要把 BR2xx 组合推到未知代际 |
| [海光](https://github.com/HYGON-AI/adapter-das/blob/main/docs/build.md) | 参考特定项目的 DTK、HIP 与框架构建组合 | 从实际驱动查型号，验证一层及设备轨。项目专用的安装版本不作通用要求 |
| [沐曦](https://github.com/MetaX-MACA/vLLM-metax) | MACA 与社区 vllm_metax 插件 | 先证实插件实际加载，检查算子路径和是否回到 CPU |
| 新硬件 | 找出项目中已跑通的设备测试、版本矩阵和原厂文档 | 固定精度验证分配、传输、矩阵乘、同步、归约、单层和完整请求。未知能力写待核实 |

本表是排查起点。按在用版本核对原文，没有验证的平台不作支持承诺。给新后端增加[扩展](extensions.md)时，保留型号与版本、最小对照、失败证据及重试信号。

## 容量和耗时估算

```bash
python3 -B "$SKILL_DIR/scripts/capacity.py" --template
python3 -B "$SKILL_DIR/scripts/capacity.py" --demo
python3 -B "$SKILL_DIR/scripts/capacity.py" capacity.json
```

Agent 从同一服务副本的配置、分配器日志与设备读数填模板。context_tokens 包含输入与保留输出，max_running 是调度上限。每个 rank 单独填预算 budget_bytes、权重 weights_bytes、其他固定开销和峰值工作区 workspace_bytes、保留空间 reserve_bytes。不要把剩余显存当成总预算后又扣一次权重。

- kv_block_tokens 和 kv_block_bytes 是每块覆盖的 token 数和本卡所有相关层的实际总字节。固定池填 kv_pool_blocks，否则为 null。没有 KV 时两项为零，池设 null。不适用统一分页模型时另按真实分组估算。
- 固定卷积或递归状态池的字节计入 workspace，state_slots 填槽位上限。没有固定上限填 null。state_bytes_per_request 只填额外增量。未知量查不到时不输出完整容量结论。
- step 可为 null。只有已知同一步的读取字节、浮点运算量、同精度实测带宽和计算速率时才填。以两项折算时间的较大者估计理想重叠情形。忽略了写入、同步和通信等开销，不设固定利用率。
- 检查 limiting_ranks 及每卡 binding。示例里 1025 个 token 每块 16，实际用 65 块。第二张卡 1040 块只容纳 16 路，即使调度上限设为 32。用真实长短混合和满上下文逐级验证，遇到资源风险及时停止增加负载。

## 离线判读时间线

```bash
python3 -B "$SKILL_DIR/scripts/timeline.py" --trace trace.json
python3 -B "$SKILL_DIR/scripts/timeline.py" --trace trace.json --window-us 8000 16000 --top 6
```

读取未压缩 Chrome JSON 数组或 traceEvents，使用带 ts、dur 的 X 完整事件，单位微秒。最多 24 MiB 和 15 万个事件，先用相应工具导出短稳态片段。原生二进制、B/E 事件对和没有设备事件的日志不能直接分析。查看未识别、忽略及缺失字段，禁止把没有识别到的算子当成零耗时。

按进程、设备和 rank 查看每组的设备忙碌并集、各算子族独占区间和多类重合区间。纯通信区间与未覆盖已知计算的通信区间含义不同。主机活动碰到设备空白只提供线索。无统一时钟不跨组对齐。找出最慢 rank 的实际依赖与同步点后才估算节省空间。定位源码可以暂时关图，验收必须回到原图配置并关闭采集。
