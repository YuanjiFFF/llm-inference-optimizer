# 从 Profiler 时间线选择下一项实验

先用无剖析的基线确认慢在哪个负载。对相同配置单独导出一段稳态时间线，去掉预热、编译和无关进程。分别采 Prefill 与 Decode 有助于减少误判。

```bash
python3 -B scripts/profile_trace.py --demo
python3 -B scripts/profile_trace.py trace.json.gz --json
python3 -B scripts/profile_trace.py operators.csv --group 1 --json
```

演示中的通信活动有 50 微秒，其中 10 微秒与计算重叠。通信独占时间为 40 微秒。先检查各卡进入集合通信的时刻，确认是否在等慢卡。即使独占占比高，也不能直接按这个比例推算收益。

## 接受的文件

- Chrome 或 PyTorch JSON 数组及 `traceEvents` 对象。只用 `ph=X` 完整事件，`ts`、`dur` 单位微秒。标注不用于设备耗时。主机 API 即使叫 AllReduce 仍归主机。
- 逐任务 CSV 支持带单位的开始时间和持续时间，如 [CANN 性能调优工具指南](https://www.hiascend.com/doc_center/source/zh/canncommercial/80RC3/devaids/devtools/profiling/CANN%E5%95%86%E7%94%A8%E7%89%88%208.0.RC3%20%E6%80%A7%E8%83%BD%E8%B0%83%E4%BC%98%E5%B7%A5%E5%85%B7%E6%8C%87%E5%8D%97%2001.pdf#page=192) 的 `op_summary` 字段。也可用 `Name,Category,Device,Start(ns),Duration(ns)`。单位支持 ns、us、µs、ms、s。类别可写 kernel、gpu_memcpy、hccl、cpu_op 等。没有类别的设备表只适用于纯设备工作。汇总表缺少时间轴，需重导出。
- 两种格式均支持 gzip。文件及解压后各不超过 24 MiB，最多 15 万条记录。过大时先切片。默认只输出分类和计数，原始事件名、参数、设备名与文件路径留在本地。

```csv
Device_id,Op Name,Task Type,Task Start Time(us),Task Duration(us)
0,MatMul,AI_CORE,10,20
0,AllReduce,HCCL,25,12
```

## 结果怎样使用

`profile-trace-v1` 按进程、设备、rank 分组，组号从 1 开始。多组时先检查各组，再用 `--group` 选择。缺标签可能混入其他进程。每组跨流取并集，同一类别嵌套只计一次。`active_us` 为活动并集，`share_pct` 为该类独占时间占活动并集的比例。重叠时间单列，不能把各类并集相加。主机时间单列，设备空白不证明主机引起阻塞。

`bottleneck` 给出优先核查方向。若重叠、空白大于等于最大独占时间，或首位并列、未知，先补证据。只有主机记录时 `host` 表示需要补采设备轨迹。搬运归为 `memory`，不能据此推断显存带宽饱和。阶段名与融合算子的归类需要现场核实。`synthetic=true` 表示内置演示或显式标记的合成 JSON，未标记文件的来源需另行核对。

用[可逆实验](optimization.md)只改变一项参数，关闭剖析后复测同一负载。若要单独核对通信覆盖和时间窗口，参见[时间线检查](backends.md)。

## 从 CPU 轨迹定位候选代码

```bash
python3 -B scripts/start.py --project ../my-engine --goal optimize --json > source-map.json
python3 -B scripts/profile_trace.py trace.json.gz --source-map source-map.json --json > hotspot.json
```

- `--source-map` 读取同一次构建的启动 JSON 或 `engine-map` JSON（至多 4 MiB、12 项）。用 `cpu.operations[].source_indices` 从零开始索引 `implementation.kernels` 或 `kernels`。只按规范化的算子类别匹配，遇到多处定义还需用符号、调用栈或实际分派核实。
- 主机轨迹中的完整 `cpu`、`cpu_op` 区间可用于划分算子。已知同一线程的正确嵌套事件计自身时间，交叉区间或未知线程保留重叠。不同线程按墙钟并集统计。只识别明确标为 `prefill` 或 `decode` 的阶段。`cpu.phases` 与 `cpu.operations` 分别覆盖同一段时间，不可相加。
- 纯 CPU 场景下，领先算子的独占时间须超过主机活动的一半且大于总空隙，才可能给出明确的 `cpu.focus`。未分类事件、多进程或设备运行时信号会限制判断。顶层 `host` 保留原意。CPU 设备别名与 `operation` 的绑定方法见[自主实验](autotune.md)。
- 确认路径后，记录实际维度、调用次数和精度，保留原路径。对照内层循环的访存顺序、归约和尾行，先用非整块输入比较输出与状态，再关闭采样对照计时。预排带来的额外内存和启动成本单列。
