# LLM Inference Optimizer

**English** · [简体中文](README.zh-CN.md) · [CPU demo](#try-the-cpu-demo) · [Agent setup](#use-with-an-agent) · [Shared GPUs](#start-on-a-shared-server) · [MIT](LICENSE)

**Your new batch size is faster. Which answers changed?**

LLM Inference Optimizer is an **agent skill and standalone Python CLI** for porting models, debugging inference and testing speedups. Compare vLLM, SGLang or a custom engine on the same inputs. Trace the first difference in a failing request, then measure how many correct answers reach users each second.

[Custom engines](references/porting.md) · [MoE routing](references/routes.md) · [Chinese accelerators](references/devices.md) · [Images and documents](references/multimodal.md) · [Serving under load](references/service.md)

## Try the CPU demo

Python 3.10+ and the standard library are enough. No GPU, model weights or API key required. On Windows use `py -3` in place of `python3`. You can also download [inference_agent.py](inference_agent.py) and run just the last line.

```bash
git clone https://github.com/YuanjiFFF/llm-inference-optimizer.git
cd llm-inference-optimizer
python3 inference_agent.py lab --demo --summary en
```

The [lab](scripts/lab.py) injects a bug into a tiny attention model. When request C inherits slot 0, it sees **18 stale entries** left by request A. The first discrepancy appears before C generates a single token.

![Request C expects 4 KV entries but gets 22. Resetting slot 0 at handover removes 18 stale entries.](assets/cache-demo.svg)

```text
Synthetic CPU lab · Request C · Step 0 · Layer 0
kv_length  Expected 4, observed 22, after reset 4
Replay passed 144 checkpoints. All 3 outputs match in reverse order.
```

Drop `--summary en` for JSON with comparison details and illustrative CPU timings. These results cover the synthetic example only.

## Let measurements choose the next trial

```bash
python3 inference_agent.py autotune --cpu-lab > cpu-trials.json
python3 inference_agent.py report cpu-trials.json --out cpu-trials.html
```

Open `cpu-trials.html` to see **why a configuration was rejected or kept**. The controller rejects stale cache state before timing it. It then measures cache reuse against full recomputation with synthetic weights on your CPU. Each new trial starts from the last accepted configuration. Results vary by machine. Use new filenames when repeating the example.

For a real engine, [define the allowed settings and budget](references/autotune.md). The agent can [read a profiler trace](references/profiling.md) and run paired trials through a trusted local adapter or audit [raw benchmark logs](references/benchmark.md). **A retry keeps the evidence from the first run.** The controller checks both execution orders, baseline noise, total throughput and large slowdowns. It can also test two approved settings together after measuring each separately. Final validation uses independent inputs. The adapter handles cleanup.

Existing plans work with single-setting search by default. Start a fresh state file for this decision policy. Keep previous results for comparison.

## Choose a starting point

| What you have | First step | What you get |
| --- | --- | --- |
| A project and a coding agent | [Connect the agent](#use-with-an-agent) | A plan tied to the code, tests and hardware you can access |
| A local checkout | [Run a read-only scan](#inspect-a-project) | Candidate model and engine paths, configuration conflicts and missing evidence |
| A server without a project | [Check the target environment](#start-on-a-shared-server) | A way to separate device visibility, live traffic and resource allocation |
| A benchmark or screenshot | [Review the comparison](references/benchmark.md) | A check of workload, generation length, quality and tail latency |
| An existing HTTP service | [Check the protocol](references/probe.md) | Requirements for a local streaming test and an alternative for incompatible endpoints |
| A profiler export | [Analyze JSON, CSV or gzip](references/profiling.md) | Device hotspots, exclusive time and overlap by group |
| Images or scanned PDFs | [Measure multimodal requests](references/multimodal.md) | Preparation time, first visible response, end-to-end P95 and scoring |
| Multiple experiment results | [Build an offline report](references/report.md) | Collapsible charts in English or Chinese, without prompts or model names |

## Use with an agent

Point a file-aware agent at [SKILL.md](SKILL.md) in this checkout. To install a project-local copy instead, replace `../my-engine` with your **existing inference project** and preview the destination.

```bash
python3 inference_agent.py install --agent codex --project "../my-engine" --dry-run
```

Remove `--dry-run` to install `SKILL.md` and `inference_agent.py`. Choose one of `codex`, `claude`, `gemini`, `opencode` or `agents`. The installer refuses to overwrite a previous install. If discovery fails, ask your agent to read `SKILL.md` at the [reported path](references/agents.md).

**A prompt to try**

> Use llm-inference-optimizer on this project. Identify the active model, runtime and hardware. Keep precision unchanged. Reproduce the baseline, then try one reversible change at a time. Show which answers changed, throughput, P95 latency and how to roll back. Ask only about missing details that block the next step.

The agent works within its permissions. The CLI supplies checks and measurements. Applying a patch and confirming results on hardware require access to the target project and runtime.

## Inspect a project

```bash
python3 inference_agent.py start --project "../my-engine" --goal optimize --no-quantization --no-speculative
```

Use an existing project directory here too. This scan reads files without importing project code, loading weights or starting a server. The two flags record constraints for the experiment. Add `--ask` for interactive prompts.

- Check `selected` against the deployed model and engine. Look in `notes` for conflicts.
- Use `implementation.sites` when available to find candidate source files and line numbers. Confirm the live execution path before editing.
- Resolve `questions` from project evidence first. A static scan leaves `runtime_verified` false.

**From a hot operation to a source line.** For a CPU engine with a local Chrome trace, link the measurements to the scan. These commands only inspect local files.

```bash
python3 inference_agent.py start --project "../my-engine" --goal optimize --json > source-map.json
python3 inference_agent.py profile-trace trace.json.gz --source-map source-map.json --json > profile.json
```

Follow `cpu.operations[].source_indices` into `implementation.kernels` for likely definitions, callers, loop patterns and correctness checks. For instance, a row-wise matrix-vector product suggests testing output-row blocking while preserving accumulation order. Verify the active code path before editing. For a legacy llama2.c checkpoint, add `--headers` to inspect the 28-byte header and check the expected file size. This cannot confirm model identity or runtime precision.

## Start on a shared server

Run these commands **on the target host or in the intended container** using the standalone file. The CLI only sees its own environment.

```bash
python3 inference_agent.py environment-info
python3 inference_agent.py device-cases --hardware S4000 --summary
python3 inference_agent.py device-cases --hardware BR166C --summary
```

The first command inspects local runtime hints. It does not connect over SSH or check live traffic. Compare memory ownership, changes in request counters and the device allocation separately. Idle counters alone cannot establish exclusive access. See the [shared-device checklist](references/backends.md).

The other commands search an offline index. `device` means a model number matched, while `vendor_only` points to a different card from the same vendor. Check `entries` and the source limitations before planning a test.

## What makes an optimization worth keeping?

| Observation | What to verify before keeping the change |
| --- | --- |
| Bigger batches raise throughput | Replay a fixed continuation, swap slots and check KV state, recurrent state and [expert choices](references/routes.md). [Find the first mismatch](references/numerics.md). |
| A new engine version produces more tokens/s | [Replay equal work](references/benchmark.md) for speed. With natural stopping, compare correct answers per second, truncations and P95 latency. |
| PDF processing gets faster | Check pages, image order, table units and citations. [Time parsing, OCR, vision encoding and generation separately](references/multimodal.md). |
| A faster kernel wins on one input shape | [Retest neighboring shapes](references/transfer.md), record regressions and keep a fallback. Verify the final choice on [held-out inputs](references/holdout.md). |

Explore **[37 conditional extensions](assets/extensions/)** and **[20 public records from 10 accelerator vendors](references/devices.md)**. The [case index](references/public.md) includes vLLM, SGLang and llama.cpp. Public cases suggest experiments. Report local results separately.

## How many answers arrive on time and are correct?

Run this example without a model or a server. The deadlines are illustrative.

```bash
python3 inference_agent.py service-report --demo --first-ms 200 --total-ms 900 --gap-ms 300
```

Of five synthetic requests, four finish successfully, two meet the latency limits and one also passes the answer and quality checks. [See how the report counts failures and ungraded answers](references/service.md).

When a local endpoint supports `return_token_ids`, add `--return-token-ids` to `probe` or `arrival` on both runs. The client checks any echoed input IDs and reports time per output token (TPOT) with its sample count. If all tokens arrive in one event, TPOT is unavailable. [Streaming protocol and timing](references/probe.md)

<details>
<summary><strong>More offline commands and optional dependencies</strong></summary>

```bash
python3 inference_agent.py check
python3 inference_agent.py start --demo
python3 inference_agent.py compare --demo
python3 inference_agent.py extensions --cases
python3 inference_agent.py profile-trace --demo
python3 inference_agent.py device-cases --hardware S4000 --plan --bottleneck attention --summary
python3 inference_agent.py media-report --demo
python3 inference_agent.py report --demo --lang en --out example.html
```

These run self-checks, illustrate discovery and comparison, and recompute published examples. The [CLI guide](inference_agent.md), most detailed guides and some command outputs are in Chinese.

Text HTTP collection uses `aiohttp`. Image and PDF checks use `Pillow` and `PyMuPDF` respectively. OCR needs Tesseract with local language packs. The vision probe prepares requests locally by default. `--send` sends the original image to a loopback service. Verify the destination before using it.

</details>

## Contribute a case

A reproducible slowdown is as useful as a speedup. [Open an issue](https://github.com/YuanjiFFF/llm-inference-optimizer/issues) or [add an extension](references/extensions.md). Include versions, hardware, precision, workload, baseline, observed change and a rollback condition. Remove credentials, internal addresses, raw prompts and private traces.

<details>
<summary><strong>Check the distribution and rebuild the standalone file</strong></summary>

Edit [scripts](scripts/), [guides](references/) or [extensions](assets/extensions/) first. Use fresh output filenames, review the generated files and update the distributed copies before running the final check.

```bash
python3 -B scripts/self_check.py
python3 -B scripts/extensions.py --check
python3 -B scripts/portable.py build --out rebuilt.py
python3 -B rebuilt.py check
python3 -B rebuilt.py guide > rebuilt.md
```

The streaming tests use a temporary loopback server with synthetic responses. They skip if `aiohttp` is missing. To isolate client CPU overhead, run [the buffered SSE benchmark](tests/bench_streaming.py) separately.

```bash
python3 -B -m unittest discover -s tests -v
```

</details>

[MIT License](LICENSE) © 2026 YuanjiFFF
