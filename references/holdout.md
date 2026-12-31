# 留出独立验收题，防止把优化做成对题库的适配

先记录哪些题已用于分析瓶颈、选批量、改算子或调采样。凡是看过结果并据此调整过方案的题，继续用来调优和回归。把同一批旧题打乱、改编号或重新拆分，不能让它们重新成为未见测试题。没有独立数据时，只报告对当前工作负载的改善。

## 拆分新数据

项目已有独立验收集时直接保留。要从未使用的新题中拆分时，先确定模型、分词器和模板。给同模板变体、同一原文的衍生问题或同一会话设置相同的匿名字符串 `group`。缺少标签时，工具只能发现相同题号与完全相同的输入 token，不能识别改写、跨分词器重复或答案泄漏。

输入沿用[采集清单](probe.md)。每行包含唯一字符串 `id` 和非空的非负整数列表 `prompt_token_ids`。可保留回放长度 `target`、参考答案 `expected_text` 和其他本地标注。以下为虚构格式示例。

```json
{"id":"q1","group":"source-a","prompt_token_ids":[1,9,8],"target":12}
{"id":"q2","group":"source-a","prompt_token_ids":[7,6],"target":8}
{"id":"q3","group":"source-b","prompt_token_ids":[5,4,3],"target":10}
```

从项目目录运行。将 SKILL_DIR 指向本 Skill 目录。只向新的本地私有目录写入。清单保留原始数据，不要上传或公开。

```bash
python3 -B "$SKILL_DIR/scripts/split_eval.py" --split questions.jsonl --out freeze-v1 --seed 42 --fraction 0.25
python3 -B "$SKILL_DIR/scripts/split_eval.py" --check freeze-v1/tune.jsonl freeze-v1/holdout.jsonl --manifest freeze-v1/manifest.json
```

- 拆分时，同组或输入完全相同的题连成一个整体，间接关联也不会拆开。按固定种子排列这些整体，近似目标比例，保持各自清单中的原始顺序。只有一个整体时拒绝拆分。种子和比例只是示例，不能看成绩后反复挑选。
- 摘要只含整份清单的摘要值、题数、连通组数、缺失组标签的题数、独立输入数和输入长度分位数等。规范化 JSON 后计算摘要，题序、分组、输入、目标长度或答案变化会触发漂移，单纯空格和字段顺序变化不会。单独保存初始摘要，避免与数据一同改写。
- 检查两个现有清单也可省略 `--manifest`，此时 `drift` 为 null，表示未检查冻结漂移。`overlap` 按题号、输入、组标识分别报告交叉数量。退出码 0 表示所做检查通过，1 表示交叉或漂移，2 表示清单、参数或文件错误。

已有两个独立清单时，执行下方命令保留原分配与顺序，将核对通过的清单和冻结摘要写入新目录。不要再跑随机拆分。

```bash
python3 -B "$SKILL_DIR/scripts/split_eval.py" --freeze existing-tune.jsonl existing-holdout.jsonl --out freeze-v1
```

## 验收时机

1. 在查看候选成绩之前，检查两组的题型、来源、长度、共享前缀比例、输出预算与真实流量是否相符。摘要中的 P50 和 P95 不能代替人工或业务分层复核。两组各自都要有足够题数覆盖目标并发，不能靠重复同一题凑满并发。
2. 用 tune.jsonl 选择方案，保留已知错题做专项回归。冻结候选版本、比较指标和质量标准后，才用 holdout.jsonl 在同一批设备上交替测基线与候选。两批成绩分开报告，注明每批样本量和限制。
3. 若依据留出结果再次修改实现，该批题转入回归集。下一轮正式验收应补充新来源。工具不能证明数据从未参与过调优，也不能自动证明模型泛化。

## 登记通过或回退

在项目目录保存不可变的 `manifest.json` 和同目录下的 `tune.jsonl`、`holdout.jsonl`。用以下命令为本次实测生成带验收题摘要的报告。将示例中的计划、构建和路径替换成实际值，先核对每题输出、评分、延迟与重复性。

```bash
python3 -B "$SKILL_DIR/scripts/compare.py" runs/plan.json --data freeze-v1/holdout.jsonl --manifest freeze-v1/manifest.json --json > runs/validation-v1.json
python3 -B "$SKILL_DIR/scripts/progress.py" --run trial01 --record holdout --build candidate1 --manifest freeze-v1/manifest.json --proof runs/validation-v1.json --note "已人工核对本次验收项，范围见报告"
```

- 验收失败时将第二条的 `holdout` 换为 `regressed`，使用真实失败证据并注明原因，按[交接流程](workflow.md)恢复。两种事件都需要项目内的冻结清单与 JSON 报告。其他测试工具的报告须包含本次实测对应的 `holdout_sha256`，其值为冻结清单中的 `holdout.sha256`，以及与当前构建一致的 `build` 或 `builds.candidate`。先用原始请求确认题集、题序和实际构建，再生成报告。只填摘要字段不能证明实测或质量。
- 同一会话再次验收时，检查所有已登记轮次。不能复用原报告，也不能让新验收题与历史验收或调优题共享输入 token 序列或来源组。换题号、改输出预算、重新排序或只替换部分题仍会被拦截。请保持组标识跨轮稳定。每份输入清单最大 64 MiB，每个会话累计读取上限 128 MiB。
- 历史记录没有绑定验收清单时，读取会显示 `legacy_unverified`。保留历史记录，人工核对已用题后另开会话。检查范围仅覆盖同一会话的已登记输入，跨会话、同义改写或提前查阅题目仍需人工排查。
