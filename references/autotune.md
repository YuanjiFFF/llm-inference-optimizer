# 用实测决定下一项实验

`autotune` 将热点、已验证的配置和实验历史合成下一次配对实验。只在给定的参数取值内搜索，不推断框架启动命令。没有配置文件时由 Agent 根据当前项目生成。第一次调用只给出候选。只有明确指定本地执行器才会自动运行项目代码。

## 先在普通电脑试跑

```bash
python3 -B scripts/autotune.py --demo
python3 -B scripts/autotune.py --cpu-lab > cpu-trials.json
python3 -B scripts/report.py cpu-trials.json --out cpu-trials.html
```

第一条用固定数字演示保留、拒绝和复测。第二条真正执行仓库的微型注意力模型。先注入缓存串请求，再验证槽位重置、小批换序和逐步状态。状态错误的配置跳过性能计时。可用配置做四组交替对照，每次计时包含五次生成。CPU 结果随负载变化，两项均标明合成来源。输出文件请使用新名称。

## 从真实配置开始

1. 从 `start`、实际启动日志和代码确认上下文，先完成[模型正确性检查](porting.md)。将模型修订、引擎及插件、设备拓扑、精度和工作量分别编码为简短、不含敏感信息的版本名。不同并发、模板、图像集或评分器分开记录。将调优集与[独立验收集](holdout.md)隔离。
2. 用 `--template` 生成计划。`space` 只写实现支持、资源允许的可逆参数。每一维 `values` 的首值是当前配置，随后按相邻关系排列。单维均为布尔、非负整数或简短枚举。固定精度、量化、推测解码、生成策略与服务上限。若取值不能自由组合，在执行器建实例前检查可行性。只对确定允许的组合搜索。
3. `goal` 选 `tok_s` 或 `correct_per_s` 时越高越好，选 `e2e_p95_ms` 时越低越好。`limits` 只填任务已给定的 `first_p95_ms`、`e2e_p95_ms`、`peak_mib` 上限。`budget` 为总候选次数（1 至 128，含复测），`repeats` 为每项配对次数（2 至 30）。独立核算每次成本、授权时段和卡时，按预算调整。没有固定提升目标。
4. 可用[性能时间线](profiling.md)生成热点数据。`focus` 支持 `compute`、`communication`、`memory`、`prefill`、`decode`、`attention`、`host`、`unknown`。`device-cases --plan` 给出[设备专项核查项](devices.md)。不要让未核对的厂商案例代替本机证据。

```bash
python3 -B scripts/autotune.py --template > search.json
python3 -B scripts/profile_trace.py trace.json --json > hotspot.json
python3 -B scripts/autotune.py --plan search.json --state session.json --profile hotspot.json
```

先把示例值改为生效配置。没有轨迹时省略后两条中的轨迹采集和 `--profile`。只查询不创建状态。给定轨迹的首张实验单在提交反馈时需传同一份 `--profile`。发生保留后旧热点失效，后续可以带上新配置的轨迹。多设备先用 `--group` 分组，不能把所有卡的活动简单相加。

## 从一个热点生成候选

CPU 项目的 `context.hardware` 使用 `cpu` 或 `cpu-t1` 这样的标签。用 `profile-trace --source-map` 将轨迹与启动报告对应。若矩阵向量乘法确为热点，先在目标工程实现保持每行累加顺序的可逆分块版本。根据目标指令集、尾行和可用内存确定实际宽度。下例展示参数片段，仅在实现有对应开关时使用。

```json
{
  "space": {
    "rows": {"focus": "compute", "operation": "matmul", "values": [0, 8, 16]},
    "skip_head": {"focus": "prefill", "values": [false, true]},
    "rope_cache": {"focus": "compute", "operation": "rope", "values": [false, true]}
  },
  "interactions": [["rows", "skip_head"]],
  "noise_pct": 0
}
```

`operation` 可选。使用源码与当前调用路径共同支持的算子类别，如 `matmul`、`gemm`、`gemv`、`dot`、`attention`、`softmax`、`rmsnorm`、`rope`、`copy` 或 `collective`。CPU 主导算子明确时优先匹配，再考虑热点类别、已测收益和未试参数。设备任务只有主机轨迹时应补采设备活动。

## 决策规则

1. A 始终是当前保留版本，B 是本次候选。按 `next_trial.order` 交替先后顺序。同一对必须用相同输入、硬件和预热条件串行运行。首次基线固定工作量与逐题质量签名。基线漂移、工作量变化或旧实验单会中断。质量、状态或资源限制失败直接回退，失败取值或失败组合在本会话隔离。
2. 目标增益统一为正值更好。先看同配置复跑的波动。可将同环境 A/A 配对变化绝对值的保守估计填入 `noise_pct`，单位为百分点。缺省为零。各轮同时估计基线相对中位绝对偏差，即基线偏差绝对值的中位数除以基线中位数。取输入值与本次、首轮估计的最大值作为波动幅度。小样本的偏差可能为零，应结合复跑判断。
3. 首轮每对改善才可直接保留。混合方向或证据不足且有正收益时，在预算内复测一次。复测始终针对相同基线和候选，合并全部配对。要求至少 80% 胜出、各轮中位数和两种顺序下的中位数为正。若最差退化大于合并中位增益的两倍则回退。中位增益不超过 1% 时至少需要五对观测，仍允许稳定的小幅提速。
4. 合并增益的均值、中位数和汇总变化均须超过波动幅度。等量任务吞吐按累计用时计算，等价于比较速率的调和平均值。延迟目标比较各轮 P95 的均值，不推断所有请求的总体 P95。上述经验规则用于筛选，未给出统计显著性。预算不足以确认时保留当前版本。
5. 默认单维搜索。若已核对兼容性，给 `interactions` 填一组允许联合试验的参数对，或在所有对都能安全组合时填 `"auto"`。两个单项都相对同一保留版本完成验证、且仅因性能未保留时，才会补测联合配置。单维候选用尽或仅剩最后一次预算时选取，每会话最多两个新组合，复测也消耗总预算。实验单的 `changed` 使用排序后的 `kernel+packing` 形式，执行器按完整 `base` 和 `candidate` 配置运行。单项已经生效时，在它上面再改一项仍是单维实验。执行器须检查每套配置是否可行。
6. `history` 中的 `gain_pct` 是本轮中位数，`evidence` 记录累计对数、胜出数、合并中位数、均值、最差一对、汇总变化、分顺序中位数和波动幅度。若首轮为 −45%、−35%、+1%，复测为 +1%、+2%、+3%，六对均值仍为负，必须回退。
7. `keep` 只更新实验基线，`retry` 与 `rollback` 都保留当前配置。执行器返回前须恢复资源并核实健康状态。没有确认恢复就中止。搜索结束后用独立输入验收，`release_authorized` 始终为 false。

旧计划可继续使用，省略新增字段时不启用联合试验。新版状态为 `autotune-state-v2`，使用新状态文件和新实验单。旧历史应留档并用原工具读取，避免更改决策规则后重写旧结论。

## 接入方式一　项目已有隔离执行器

```bash
python3 -B scripts/autotune.py --plan search.json --state session.json --runner local_trial.py --steps 1
python3 -B scripts/autotune.py --plan search.json --state session.json --runner local_trial.py
python3 -B scripts/autotune.py --plan search.json --state session.json > trials.json
python3 -B scripts/report.py trials.json --out review.html
```

`local_trial.py` 为由 Agent 根据项目实现并审查的本机 Python 适配器。拥有当前用户的执行权限，不是沙箱。只在明确授权的隔离资源上使用。脚本从标准输入读取一份 `next_trial`，按显式白名单把参数映射到框架，不执行数据中的命令。验证配置、复跑数值及混批测试，按要求取样。在 finally 中恢复本实验占用的资源并复查健康。标准输出只写一份 JSON 对象，原始日志另存于私有实验目录。先用 `--steps 1` 核实一次，然后省略该项可自动迭代至终止。默认每次执行器超时 600 秒，可用 `--timeout` 修改。适配器应自行管理子进程、清理和超时。

一次反馈的结构如下。下例只展示一对，实际 `pairs` 必须逐一匹配实验单里的 `order`。将占位符替换为真实摘要。也可将相同结构写为 JSON 文件，用 `--feedback measured.json` 单步回填，无需执行脚本。

```json
{
  "ticket": "<next_trial.ticket>",
  "restored": true,
  "state_ok": true,
  "pairs": [
    {
      "order": "AB",
      "base": {"workload_sha256":"<digest>","output_sha256":"<digest>","count":8,"correct":7,"failures":0,"tok_s":100},
      "candidate": {"workload_sha256":"<digest>","output_sha256":"<digest>","count":8,"correct":7,"failures":0,"tok_s":104}
    }
  ]
}
```

- 每组给出目标指标和所有约束指标。计数非负，摘要为 64 位小写十六进制 SHA-256。工作量摘要包含题序、输入、预算、并发和评分口径。输出摘要覆盖逐题文本、token 序列、停止标记与判分结果。不能只哈希答对总数。输出有合理差异的随机生成任务应另做人工或任务级验收，不自动保留。
- 先验失败可返回 `state_ok=false` 和空 `pairs`。没有恢复就不得填 `restored=true`。计数与摘要来自执行器，工具无法替它证明实验真实。标记合成、未声明的字段或不完整证据拒绝写入。
- 单会话绑定计划与适配器文件摘要。保持同一种采集方式。不在状态中存请求原文、密钥或脚本。单文件最多 8 MiB。用私有目录保存历史。状态校验只用于检测误改。

## 接入方式二　从原始流式压测日志接入

使用标准 [probe](probe.md) 和 [compare](benchmark.md)。每个搜索会话限一档并发。取得实验单后，以 `a-` 和 `b-` 分别拼接完整 `ticket` 作为两臂的 `--build` 及计划标签，`variable` 填 `changed`。把真实构建和参数另行绑定实验单。`controls` 中的硬件、模型修订与精度必须匹配 `context`。两臂在同一主机按每对要求交替发起，`--rounds 1` 配合 `--start-round` 写成独立文件。使用自然结束、精确判分、完整输出 ID 和可核对的响应模型名。

```bash
python3 -B scripts/autotune.py --plan search.json --state session.json --compare-plan measured-plan.json --state-verified --restored
```

只在已验证数值、缓存与恢复后传这两个确认参数。工具重新读取逐题记录，核验时间顺序、输出、评分与工作量。缺少真实设备峰值时不能验证显存限制，改用设备感知的执行器。若基线有截断、疑似重复或空白，先诊断再重新建立基线。提前中断和请求失败的轮次不可删题后提交。

## 故障恢复

同一状态文件只允许一个写入者。超时或异常中止可能留下 `.pending`，强制终止还可能留下 `.lock`。先确认原进程已经退出并核实试验实例、资源、配置和健康状态，只有核实锁已失效才清理本次锁。确认恢复后使用同一计划和状态加 `--confirm-restored`，清除待处理标记后再继续。已确认的历史按原证据重放。不可清除他人的锁或按名称批量结束服务。
