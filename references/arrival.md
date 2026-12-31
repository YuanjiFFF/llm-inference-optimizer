# 计划到达与突发回放

[固定并发采集](probe.md)完成一题后才发下一题，服务变慢时新请求也会减少。这里提前固定每道题的到达时刻。即便前一题还没完成，后续请求也按计划进入客户端队列。适合检查排队、突发流量与用户实际等待。不能用一轮结果承诺服务容量。

## 先确认环境

只在已获准的隔离测试实例运行。使用 Python 3.10+ 和 aiohttp，接口、输入、认证及精确评分沿用 [probe.py 的约定](probe.md)。仅支持本机 `/v1/completions` 流式自然回答。工具不会启动、停止或改动服务。先用少量合成题验证接口，预热题单独运行。按授权的并发上限，从小规模逐级测，不在生产端主动制造过载。

## 选择一种到达方式

`--require-token-ids` 只核验已返回的增量 ID。`--return-token-ids` 会向支持该扩展的服务主动请求 ID。选项和[固定并发](probe.md)一致。服务报告中的首段时限从计划到达算起，首个输出 ID 的延迟从实际发出算起，两者间的差还受空白输出和分块影响。

从 Skill 目录执行。每次使用新的输出文件。以下参数为示例，须按实际资源调整。

```bash
python3 -B scripts/arrival.py --self-test
python3 -B scripts/arrival.py --url http://127.0.0.1:8000 --model MODEL_ALIAS --build baseline-v1 \
  --data questions.jsonl --out steady.jsonl --rps 2 --concurrency 8 --limit 512
python3 -B scripts/arrival.py --url http://127.0.0.1:8000 --model MODEL_ALIAS --build baseline-v1 \
  --data burst.jsonl --out burst-result.jsonl --schedule --concurrency 2 --limit 512
```

- `--rps 2` 从 0 毫秒起每 500 毫秒到达一条。速率指计划到达率。每题每轮只运行一次，持续时间由清单长度决定。
- `--schedule` 读取每行的 `scheduled_ms`，均为相对于本轮开始的非负毫秒数，按非递减顺序给出。相同值表示同时到达。下例中三题同时到达，在途上限为 2，第三题会排队。

```jsonl
{"id":"a","prompt_token_ids":[10,11],"scheduled_ms":0}
{"id":"b","prompt_token_ids":[12,13],"scheduled_ms":0}
{"id":"c","prompt_token_ids":[14,15],"scheduled_ms":0}
{"id":"d","prompt_token_ids":[16,17],"scheduled_ms":500}
```

- `--concurrency` 是客户端同时发出的在途上限。超出后按原顺序排队，不能用这个值代替设备实际批量。每次只对计划中的有限清单发请求。每轮等全部请求完成或超时才开始下一轮。
- `--timeout` 默认 600 秒，约束客户端开始发送后的 HTTP 请求。排队时间另计，不能替代用户可接受的总时限。默认一轮。用 `--rounds`、`--start-round` 控制轮数与编号。答案唯一且含 `expected_text` 时可用 `--score-exact`。

## 读数与复测

每行是一轮 JSON。记录计划题数、轮数和起始编号，保留失败题。输出到每轮结束才写入，中途停止时该轮可能没有记录，需对照预定的清单和轮次检查完整性。出现失败时全部轮次完成后返回 1。定时到达记录的 `client.load` 为 `scheduled-arrival-v1`。按[服务验收](service.md)汇总，不直接混入固定并发对照表。

| 字段 | 从哪里算起 |
|---|---|
| dispatch_lag_ms | 计划到达到客户端实际放入队列，反映本地调度滞后 |
| client_queue_ms | 放入队列到开始发送，包含等待空闲并发槽及任务调度 |
| client_wait_ms | 计划到达到开始发送，等于上两项之和 |
| first_visible_ms − scheduled_ms | 用户从计划到达到收到首段可见文字的总等待 |
| end_ms − scheduled_ms | 从计划到达到请求完成或失败的全程耗时 |

默认报告实测吞吐和等待分布。需要计算每秒答对数时，准备已逐题判分的记录，例如有唯一答案时用 `--score-exact` 采集。上面的突发输入只演示排队，未提供标准答案，因此答对数未知。

```bash
python3 -B scripts/service_report.py burst-result.jsonl
```

客户端积压严重时，发到服务的实际速率可能低于计划，不能据此认定服务端独自造成拥堵。先查本机调度、在途上限、实际发送曲线，再核对服务队列和设备时间线。两版对照要固定题序、到达计划、超时、并发上限、输出策略和评分器。检查每秒答对数与全部计划请求数，同时列出请求失败、截断、重复和最长可见输出间隔。
