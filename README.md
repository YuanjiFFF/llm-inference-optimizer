# LLM Inference Optimizer

**English** · [简体中文](README.zh-CN.md) · [Try the CPU demo](#try-the-cpu-demo) · [Use with an agent](#use-with-an-agent) · [MIT](LICENSE)

**Port an unfamiliar model. Trace a wrong answer. Prove the speedup holds under load.**

LLM Inference Optimizer is a portable skill for coding agents and a standalone Python toolkit. Compare engine versions, break down prefill and decode time, and audit benchmark results. When a faster batch changes an answer, replay the same request layer by layer to find the first divergence in your traces.

[Custom engines](references/porting.md) · [Chinese accelerators](references/devices.md) · [MoE routing](references/routes.md) · [Images and documents](references/multimodal.md) · [Serving under load](references/service.md)

**Try the demo with one Python file. No GPU, model download, API key or third-party packages required.**

## The bug a throughput chart can miss

A request runs correctly on its own. After another request finishes, the scheduler reuses its cache slot. What did the new request inherit?

![At step zero, request C sees 22 KV entries instead of 4. Resetting slot 0 removes 18 entries left by request A.](assets/cache-demo.svg)

In the [included CPU lab](scripts/lab.py), the first mismatch is in `kv_length` at **request C, step 0, layer 0**. Reset the slot on handover and **all 144 sampled checkpoints match**. The three requests also produce the same greedy outputs when run in reverse order. You can reproduce the fault and the fix locally.

## Try the CPU demo

Use Python 3.10 or later. On Windows, replace `python3` with `py -3`. Already have [inference_agent.py](https://raw.githubusercontent.com/YuanjiFFF/llm-inference-optimizer/main/inference_agent.py)? Run just the last line from its directory.

```bash
git clone https://github.com/YuanjiFFF/llm-inference-optimizer.git
cd llm-inference-optimizer
python3 inference_agent.py lab --demo
```

Look for `fault.first.node` → `kv_length`, `repair.replay.failed` → `0` and `repair.reversed_order_equal` → `true`. The lab injects a fault into a tiny synthetic attention model. Its CPU timings illustrate the experiment design only.

| Try next | What you get |
| --- | --- |
| `python3 inference_agent.py check` | Offline self-checks for the bundled tools |
| `python3 inference_agent.py start --demo` | A sample project scan with detected settings and open questions |
| `python3 inference_agent.py compare --demo` | A three-round comparison with per-round variation, token checks and limitations |

## Where it helps

Bring your existing profiler, benchmark harness or serving stack. Use this workflow to decide **what to change, how to test it and when to roll it back**.

| Your question | What to check | Start here |
| --- | --- | --- |
| Our engine has no adapter for this model. Where do I start? | Trace registration, map checkpoint tensors to shards, then verify one request against a reference. | [Porting](references/porting.md) · [Source discovery](references/discovery.md) |
| Why did a larger batch change an answer? | Replay a fixed continuation. Swap request order and slots. Compare KV state, recurrent state and MoE expert choices. | [Numerical checks](references/numerics.md) · [MoE routing](references/routes.md) |
| Why is the accelerator idle? | Check which backend actually ran. Separate CPU fallback, padding, communication waits and graph compilation. | [Backend checks](references/backends.md) · [Ascend](references/ascend.md) |
| Did a faster PDF pipeline skip content? | Check page coverage, image order, table units and citations. Time parsing, OCR, vision encoding and generation separately. | [Images, PDF and Office](references/multimodal.md) |
| Tokens/s went up. Did users benefit? | Replay equal work for engine speed. Measure correct answers per second and P95 latency on natural responses, then test bursts. | [Benchmarking](references/benchmark.md) · [Service validation](references/service.md) |

## An experiment library that remembers failures

The repository includes **37 conditional extensions** and **16 public accelerator records across 10 vendors**. Search examples from vLLM, SGLang and llama.cpp, or look up Ascend, Moore Threads, Cambricon and other accelerators. The records distinguish measured results from compatibility notes and flag vendor-only matches.

A faster kernel at one matrix shape may regress at another. Each project starts from its own baseline. The workflow checks which past findings apply, tests one change at a time and keeps a rollback path. Use [held-out inputs](references/holdout.md) to verify the final choice.

```bash
python3 inference_agent.py device-cases --hardware 910B3
python3 inference_agent.py device-cases --modality vl
python3 inference_agent.py extensions --cases
```

[Public experiments](references/public.md) · [Hardware index](references/devices.md) · [Choosing an optimization](references/optimization.md) · [Reusing results safely](references/transfer.md)

## Use with an agent

Choose one setup. Give a file-aware agent the path to [SKILL.md](SKILL.md) in the full checkout, or preview a project-local installation. Replace `/path/to/project` with the existing **inference project** you want to optimize.

```bash
python3 inference_agent.py install --agent claude --project /path/to/project --dry-run
```

Check the destination, then remove `--dry-run` to install. Choose `claude`, `codex`, `gemini`, `opencode` or `agents`. See [agent setup](references/agents.md) for directory layouts. Try this prompt once the agent can read the workflow.

> Optimize this inference project. Identify the active model, runtime and hardware. Keep the current precision and leave quantization and speculative decoding off. Reproduce the baseline, then try one reversible change at a time. Show me which answers changed, throughput, P95 latency and how to roll back. Ask only about missing details that block the next step.

The agent can inspect code, implement changes and run tests within its permissions. If you only have logs, ask for a benchmark review. Hardware claims require measurements on the target system.

## Use the CLI directly

```bash
python3 inference_agent.py start --project /path/to/project --goal optimize --no-quantization --no-speculative
```

This scan reads local evidence without importing the target project, changing its code or starting a service. The flags record experiment constraints. Add `--ask` for interactive clarification. Use `--goal port` for a new model or `--goal diagnose` for a regression. The [CLI guide](inference_agent.md) and most in-depth guides are in Chinese, as are some command outputs.

<details>
<summary><strong>Optional dependencies and data handling</strong></summary>

The offline demo and basic scans use the Python standard library. Text HTTP collection uses `aiohttp`. Image inspection uses `Pillow`, PDF inspection uses `PyMuPDF` and OCR requires local Tesseract language packs. Install only what your task needs.

The vision probe prepares a request locally by default. Adding `--send` sends the original image to a loopback service. Verify the destination and your testing budget before running live probes. Keep credentials, weights, raw prompts, documents and private traces out of public issues and commits.

</details>

## Contribute a case

A reproducible regression is as useful as a speedup. [Open an issue](https://github.com/YuanjiFFF/llm-inference-optimizer/issues) or submit an [extension](references/extensions.md) with the model revision, runtime, hardware, precision, workload, baseline, changed behavior and rollback condition. Include a case where the advice should **not** apply.

<details>
<summary><strong>Validate sources and rebuild the standalone CLI</strong></summary>

Edit [scripts](scripts/), [guides](references/) or [extensions](assets/extensions/) first. Run these commands from the repository root with fresh output filenames. Review the generated files before replacing the distributed copies.

```bash
python3 -B scripts/self_check.py
python3 -B scripts/extensions.py --check
python3 -B scripts/portable.py build --out rebuilt.py
python3 -B rebuilt.py check
python3 -B rebuilt.py guide > rebuilt.md
```

</details>

## License

[MIT](LICENSE) © 2026 YuanjiFFF
