# 用实测决定下一项实验

`autotune` 将热点、已验证的配置和实验历史合成下一次单参数对照。只在给定的参数取值内搜索，不推断框架启动命令。没有配置文件时由 Agent 根据当前项目生成。第一次调用只给出候选。只有明确指定本地执行器才会自动运行项目代码。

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

## 决策规则

- 每轮只改当前保留版的一维。优先匹配热点，再综合本轮会话的保留次数、尝试次数和收益中位数，给未试维度探索机会。相同优先级先选相邻值。已测试整套配置不重复尝试，方向混合的配对最多额外复测一次。另一维改变后可重新评估某个值。
- `next_trial` 中 A 是当前保留版，B 是本轮候选。按 `order` 交替先后顺序。每对使用相同输入和预热条件，在同一硬件上串行运行，记录完整回答、判分与有效状态。签名和逐题质量按首次基线固定。基线漂移、工作量变化或旧实验单会中断。
- `keep` 要求每对改善，状态、输出、答对数和资源限制都通过。`retry` 保持原配置并重复同一候选。`rollback` 保留上次通过的版本。质量下降、输出改变或已知状态异常直接拒绝。拒绝记录也用于后续排序。极小收益仍需查漂移和样本量。
- 决策只作用于下一次实验参数。执行器必须在返回前恢复试验资源并检查健康。没有确认恢复就中止。预算用尽或没有未试邻居时返回 `independent_validation_required`，以未参与调优的输入另测保留版。保守的单维搜索可能错过需同时打开两项才生效的组合。可另建[交互对照](benchmark.md)。`release_authorized` 始终为 false。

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
