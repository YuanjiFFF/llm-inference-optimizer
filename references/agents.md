# 在不同 Agent 中使用

同一套推理方法可通过标准目录、独立命令行或纯文本使用。默认只在用户授权的项目内工作。安装位置只负责发现入口，实际能力由当前 Agent 的文件、命令、网络和设备权限决定。不要声称另一个客户端已经安装或通过实机测试。

## 标准目录

让完整目录名与入口声明一致，即 `llm-inference-optimizer`。目录下保留 SKILL.md、scripts、references 和 assets 的相对位置。agents/openai.yaml 只提供特定界面的展示信息，工作流和脚本不依赖该文件。不同环境要分别安装。

| 工具 | 项目内的完整目录放置位置 | 核对来源 |
|---|---|---|
| Claude Code | `.claude/skills/llm-inference-optimizer/` | [Claude Code](https://code.claude.com/docs/en/skills) |
| Gemini CLI | `.gemini/skills/llm-inference-optimizer/` 或共享目录 `.agents/skills/llm-inference-optimizer/` | [Gemini CLI](https://geminicli.com/docs/cli/skills/) |
| OpenCode | `.opencode/skills/llm-inference-optimizer/` | [OpenCode](https://opencode.ai/docs/skills/) |
| Codex | `.agents/skills/llm-inference-optimizer/` | [Codex](https://developers.openai.com/codex/skills/) |
| 其他支持 Agent Skills 的客户端 | 按客户端文档选目录，保持目录名及入口名一致 | [Agent Skills 格式](https://agentskills.io/specification) |

同一客户端避免重复装到两个搜索目录。未自动识别时，直接让 Agent 读取入口的实际路径。只加载与任务有关的参考资料。

## 独立命令行

如果拿到的是单文件 `inference_agent.py`，在项目根目录使用 Python 3.10+。不需要任何指定厂商的客户端、账号或模型 API。基础工具只使用 Python 标准库，文本 HTTP 采集额外需要 aiohttp。图片与 PDF 分别按需使用 Pillow、PyMuPDF 和本地 Tesseract，参阅[图文入口](multimodal.md)。Windows 可用 `py -3` 代替 `python3`。

```bash
python3 inference_agent.py guide
python3 inference_agent.py check
python3 inference_agent.py start --project . --goal optimize
python3 inference_agent.py docs optimization
python3 inference_agent.py compare --demo
```

有标准目录支持时，可以让独立工具生成项目入口。选用 claude、gemini、opencode、codex 或 agents 之一。仅在用户要求安装的项目里执行。先预览目录，确认后执行不带 `--dry-run` 的同一命令。已有目录不会被覆盖。该入口只加载同目录的独立命令行，无需原始目录。

```bash
python3 inference_agent.py install --agent claude --project . --dry-run
python3 inference_agent.py install --agent claude --project .
```

## 能力不足时

- 能读文件，不能执行命令。读取入口和有权访问的配置，做静态诊断，给出可复核的修改建议。没有执行记录就标明未实测。
- 只有对话。把通用文字指南发给 Agent，按用户提供的日志、截图和片段工作。不要假设能直接看见另一会话、私有文件或设备。
- 缺网络。优先用本地模型配置、参考实现及已有资料。版本支持范围待核实。
- 缺设备。用合成样例检查工具和比较逻辑，不能报告硬件吞吐。
- 有执行能力。把实验文件放在项目的私有目录，脚本从实际工具目录调用。不要把项目拷贝到安装目录或上传私有配置。

## 维护者更新独立工具

从仓库根目录运行 `python3 -B scripts/portable.py build --out rebuilt.py`，使用尚不存在的输出文件名。仅导出指定的脚本、文档与内置经验，不扫描用户工作区、模型、密钥或私有扩展。用 `python3 rebuilt.py check` 验证，执行 `python3 rebuilt.py guide` 核对配套说明。确认后再更新发行文件。
