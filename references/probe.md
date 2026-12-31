# 可选的本机 HTTP 测试

优先复用已经核准的测试工具。没有现成客户端时，可用 `scripts/probe.py` 对已运行、获准测试的本机服务发请求。Python 3.10+，仅客户端依赖 `aiohttp`。不会启动、停止或修改服务。离线分析无需安装此依赖。

## 先确认接口和工作量

- 只接受 `http://127.0.0.1:端口` 或 `http://[::1]:端口`，不走环境代理、不跟随重定向。只在确有需要时为该进程设置 `LLM_PROBE_KEY`。不要在命令、报告或示例里粘贴密钥。
- 接口需支持 `/v1/completions`、整数 token ID 输入、流式 SSE、`stream_options.include_usage`、`add_special_tokens=false`、`ignore_eos` 和结束标志 `[DONE]`。等长回放还需 `min_tokens`。先用独立小样本验证。若不兼容，改用框架原生工具导出同口径记录。
- 输入为 UTF-8 JSONL。预先冻结模型、分词器、模板、特殊 token、题序和每题目标长度。每行一个唯一的匿名 ID，题数至少等于客户端并发。下面两个输入完全虚构，仅说明格式。

```json
{"id":"a","prompt_token_ids":[11,23,41],"target":7}
{"id":"b","prompt_token_ids":[11,28,59,13],"target":12}
```

## 执行

在 Skill 目录运行。先独立预热，预热题不放入正式文件。按版本逐个切换测试实例，每次执行使用一个全新文件。

```bash
python3 scripts/probe.py --url http://127.0.0.1:8000 --model MODEL_ALIAS --build baseline-v1 \
  --data questions.jsonl --mode replay --concurrency 2 --rounds 3 --limit 512 --out a-replay.jsonl
python3 scripts/probe.py --url http://127.0.0.1:8000 --model MODEL_ALIAS --build baseline-v1 \
  --data questions.jsonl --mode natural --concurrency 2 --rounds 3 --limit 512 --out a-natural.jsonl
```

- 逐轮交替执行两个版本时，第一对都使用 `--rounds 1 --start-round 1`，第二对使用 `--rounds 1 --start-round 2`，以此类推。分别使用新文件名，按组将文件列入比较计划。
- `replay` 每题生成 `target` 个 token，范围为 1 到 `--limit`，只比较性能。`natural` 忽略输入中的目标长度，正常响应 EOS，最大生成量由 `--limit` 统一指定。两种模式都使用 temperature=0、n=1。
- 客户端维持指定并发，有空位立即补入下一题。单请求超时默认 600 秒，用 `--timeout` 调整。服务端单批上限、实际在途峰值和缓存策略需要独立核实。

## 可选的本地判分

给每条自然回答输入加上非空字符串 `expected_text` 并传 `--score-exact`，用去掉首尾空白的可见文本做精确匹配。仅适合答案唯一、要求严格相等的任务。开放题或等价表达沿用项目的评分器，不能用精确匹配结果代替模型能力。回放模式拒绝此参数。

每轮包含 `client`，记录构建标签、请求模型名摘要、固定生成策略、客户端负载与判分方式。用不含内部信息的 `--build` 标明实际版本及设置，与计划保持一致。服务端返回的模型名只保存摘要，缺失另行标明。名称相同不能证明权重相同。跨版本别名与逐题变化的检查见[公平对照](benchmark.md)。

## 逐 token 复核

若服务可以返回新增输出 ID，在 SSE 的每条 `choices[0]` 上使用可选字段 `token_ids`。明确按增量提供，同一个 ID 不重复累计。下例展示两种能解码成相同文本的假设响应片段。它们分属两个不同请求。

```json
{"choices":[{"index":0,"text":"the","token_ids":[100,255]}]}
{"choices":[{"index":0,"text":"the","token_ids":[373,85]}]}
```

空文本片段可以携带 ID。计入 `completion_tokens` 的 EOS 也需提供，结束后不得再追加。只接受非负整数列表。若出现该字段的非 null 值，全流拼接后的总数必须与 usage 相等，部分返回或错误计数标记为失败。客户端只保留输出序列摘要 `token_ids_sha256`、计数与时序，不保存 ID 序列。

| 本机接口行为 | `probe` 和 `arrival` 的选项 |
|---|---|
| 只有文本和 usage | 保留默认参数。缺少 ID 时不推算 TPOT。 |
| 默认返回增量 ID | `--require-token-ids` 检查完整性，保持请求体不变。 |
| 需要显式请求，支持 [vLLM completions 扩展](https://docs.vllm.ai/en/v0.32.0/api/vllm/entrypoints/openai/completion/protocol/) | `--return-token-ids` 发送 `return_token_ids=true` 并要求完整增量 ID。先用短请求核对实际版本。 |
| 需要其他参数或返回累计序列 | 用协议适配器先转为增量，核对词表、EOS、停用词及模板。 |

服务若在顶层或 `choices[0]` 回传 `prompt_token_ids`，客户端核对长度、类型和完整序列摘要。即使长度相同，ID 不同也会记为 `prompt_token_ids_mismatch`。`prompt_ids_verified_n` 只数成功且核对过回传输入的请求。未回传只能核对 usage 中的数量。回传一致也不能证明模型内部使用了相同的状态。

启用 ID 可能增加网络和解析开销。对照两组须使用同一选项。若生产流量只传文字，另测默认配置并分开报告。

旧记录和只发文本的服务仍可计算吞吐。没有 ID 时只报告可见文本摘要的一致性，不能靠重新分词补证据。对照 JSON 的 `token_evidence` 列出内部实验组、每轮差异、缺失和跨轮变化，外部竞品不参与内部一致性判断。`output_verified` 表示内部组的输出文本和 ID 均对齐，不代表任务答对。外部吞吐目标中的 `met` 仅为算术比较，另查 `met_with_output_evidence`，并独立验证任务质量与数值状态。

在 `arms.<组名>.compiler` 填写脱敏的编译器版本及实际选项，也可在各组相同的 `controls.compiler` 统一声明。自研内核还需对照上游高性能编译配置。A→B→A 的 `bracket_summary` 先逐轮对较快基线计算增幅，再取中位数。若前后基线绝对差值达到或超过候选与较快基线的绝对差值，会提示该轮易受漂移影响。极小样本上该检查不能替代重复测量。

## 解释记录

`client.timing_policy` 为 `sse-frame-received-v2` 的记录，在客户端读完 SSE 事件、解析 JSON 前计时。正常流的 `end_ms` 记在收到 `[DONE]` 时，避免把最终摘要与判分耗时算进单条响应延迟。下一条请求仍会受到客户端处理速度影响。两个版本的采集结果不混用。

完整增量 ID 流额外记录 `token_timing`。只计携带新增 ID 的事件，忽略空列表、单独的 usage 帧和结束标记。

- `id_ttft_p95_ms` 汇总从实际发出到首个带输出 ID 事件的等待。首个 ID 可能没有可见文字。
- 单条请求的客户端 TPOT 为 `(last_ms − first_ms) / (输出 ID 总数 − first_count)`。若总共 5 个 ID，首包 2 个，后续 3 个用时 36 ms，结果为 12 ms/token。该值包含传输与分块影响，不能推导设备单步耗时。
- `client_tpot_p95_ms` 是上述请求均值的 P95。只有一包、没有完整 ID 或时间差为零时，该请求不计入 TPOT。用 `id_ttft_n`、`client_tpot_n` 和 `bundled_first_n` 核对各自覆盖量与首包含多个 ID 的请求数。无有效样本时分位数为 null。

每行一轮，含 `mode`、`concurrency`、`round` 和按原始题序排列的 `requests`。记录的 `start_ms`、`first_ms`、`second_ms`、`end_ms` 共用本轮单调时钟起点，单位毫秒。首段和第二段指非空文本片段，可能合并多个 token，不能把片段间隔当成逐 token 间隔。没有第二段时该字段为 null。

另记 `first_visible_ms`、`visible_chunks` 与 `max_gap_ms`。只计去掉空白后仍有文字的片段。第一项为相对本轮起点的时间，扣除 `start_ms` 才是发送后的等待。最后一项是连续两个可见片段间最长停顿，只有一段时为空。若先输出空格或提前发一个字，必须同时报告可见首段、最长停顿和完整响应。固定并发工具保留原首段口径，用户等待按[计划到达](arrival.md)与[服务验收](service.md)核算。

若同一流返回不同响应 ID 或模型名、输出计数倒退、总数不符、结束后继续输出或缺失结束标记，保留失败原因 `failure`。工具按服务端 usage 核对输入数量、输出上限和回放长度。请求异常时保留该行并标记 `ok=false`，未取得的计数或时间为 null。所有轮次完成后返回 1。不要删除异常题后再计算总分。全为空白的响应会标记异常。重复标点需单独抽查。

保存匿名 ID、计时、计数、采集设置、可选判分及摘要，不保存输入和响应原文。输入摘要对无空格的整数数组 JSON 做 SHA-256，输出摘要对拼接后的可见文本 UTF-8 做 SHA-256。二者都只用于一致性检查。连续 32 个相同非空白字符触发 `repeat`，可能误报，不能代替评分。需质量验证时，用本地评分器在计算摘要前对同一份响应判分，按 ID 与轮次补充结果。保留模型版本、硬件、构建、服务参数等独立运行清单。

## 单独复测客户端 CPU 开销

在源码仓库运行 `python3 -B tests/bench_streaming.py`。默认只比较每帧重建 JSON 解析器和复用解析器。要比较两个版本的完整接收与校验逻辑，可把旧版采集器另存为 `../previous_probe.py`，追加 `--baseline ../previous_probe.py`。该参数会导入并执行指定的本地 Python 文件，只传自己信任的版本。单文件发行版不含此开发测试。

脚本在内存中回放相同的 SSE 字节，分别测纯文本和携带输出 ID 的流。每条请求有 512 个输出事件，另含用量和结束帧。每组先预热 2 对，再交替顺序测 12 对，每对每版 48 条。对比回答摘要、输出 ID 摘要、判分和停止信息，结果不一致就中止。`median_paired_reduction_pct` 先逐对计算 `100 × (1 − 新版 CPU 时间 / 旧版 CPU 时间)` 再取中位数。结合每对原始数据和快于基线的组数判断波动。

这项微基准只测客户端接收、解析与校验。它没有真实网络、排队或模型计算。评估服务吞吐时应使用同一版客户端分别跑两个服务。

仓库的[完整采集对照记录](https://github.com/YuanjiFFF/llm-inference-optimizer/blob/main/tests/evidence/streaming-client-cpu.json)使用旧版 `af9d8e5` 和记录中标明摘要的新版脚本，在 Python 3.12.16 上执行。纯文本每条请求的 CPU 时间按配对中位数下降 25.2%（12/12 对下降），带输出 ID 时下降 18.8%（11/12 对下降）。[仅替换解析器的对照记录](https://github.com/YuanjiFFF/llm-inference-optimizer/blob/main/tests/evidence/streaming-decoder-cpu.json)另列。两组实验各有波动，结果不能相加，也不作为后续版本的通过门槛。

## 区分空白续写和协议失败

默认拒绝没有可见文字的回答。基础续写模型有时生成连续换行。保留原异常记录后，若需要核算固定工作量，用独立记录重跑整组，显式传入 `--require-token-ids --diagnose-whitespace`。仅在非空字符流、每个 token 的 ID、结束帧和计数都完整时，才将纯空白流标记为 `whitespace_only`，允许测量计算成本。无内容、缺少 ID 或不完整的流仍失败。复核结果中的 `whitespace_ids` 和自然模式 `capped_total`。不要丢掉这些题，不要把该模式的传输成功等同于有效回答，不能用来证明服务通过验收。

若有完整 token ID，额外检查末尾长度为 1 到 16 的短周期。相同周期连续至少四次且覆盖至少八个 token 才标记。只保留周期和覆盖长度，合并进重复提示。合法列表或代码也可能重复，须结合原始输入与本地输出判断。天生不会回答指令的续写模型应另测合适的任务，不能靠改变测试后处理或删除空白样本获得更好的分数。
