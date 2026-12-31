#!/usr/bin/env python3
# inference-agent-cli: built-in diagnostics
"""Portable inference utilities for any agent with local Python 3.10+.
Try 'lab --demo --summary en' (or 'zh'), 'check' or 'start --project . --goal optimize'.
Run 'guide' for the workflow and 'environment-info' on the target host for local hints.
No host application, provider SDK, network connection or account required for offline tools.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

PROGRAM = 'inference_agent.py'
SLUG = 'llm-inference-optimizer'
PLATFORMS = {'claude':'.claude','gemini':'.gemini','opencode':'.opencode','codex':'.agents','agents':'.agents'}
TOOLS = ('start','inspect_model','environment_info','extensions','check_weights','check_trace','cache_plan','check_routes','gguf_info',
         'split_eval','probe','compare','arrival','service_report','self_check',
         'engine_map','checkpoint','capacity','timeline','progress','baseline','lab','device_cases','page_probe','office_probe','vision_probe',
         'profile_trace','autotune','media_report','report')
TOPICS = ('discovery','porting','numerics','routes','gguf','optimization','transfer','benchmark','holdout',
          'probe','arrival','service','extensions','cases','public','workflow','ascend','backends','devices','multimodal',
          'profiling','autotune','report')

GUIDE = """# 大模型推理优化 · 通用 Agent 工作指南

可以直接把以下工作要求发给能读文件的 Agent。只有聊天能力时，就根据已提供的材料做静态分析。

> 请先识别当前模型、推理框架、设备和约束。在保证正确性与精度的前提下尽量提速，保留已验证的最佳版本。直接处理能确认的事项，只问会影响下一步的缺失信息。不预设提升比例或对标框架。

## 有本地命令权限时

在待优化的项目根目录操作。以下示例假定 inference_agent.py 在该目录，放在其他位置时用实际路径。使用 Python 3.10+。Windows 可用 py -3 替代 python3。没有这个文件时仍可按下方步骤分析，不要报告工具已经执行。

```bash
python3 inference_agent.py check
python3 inference_agent.py start --project . --goal optimize
python3 inference_agent.py docs workflow
python3 inference_agent.py docs backends
python3 inference_agent.py docs ascend
python3 inference_agent.py docs devices
python3 inference_agent.py device-cases --summary
python3 inference_agent.py docs multimodal
python3 inference_agent.py lab --demo
python3 inference_agent.py docs
python3 inference_agent.py docs optimization
python3 inference_agent.py docs public
python3 inference_agent.py extensions --cases
python3 inference_agent.py extensions --show metal-gemma-repro
python3 inference_agent.py baseline --template
python3 inference_agent.py compare --demo
```

extensions --cases 离线复算公开报告的成对数据。用 docs public 查找反例和独立用户对照方法。外部报告不计入本地成绩。check 只做离线自检。compare --demo 只展示合成数据。start 默认只读，输出 JSON。按需阅读对应主题，不要把所有文档一次性塞给模型。可运行 python3 inference_agent.py 命令名 --help 查看参数。文本 HTTP 采集另需 aiohttp。图片与 PDF 检查按需使用 Pillow、PyMuPDF 与本地 Tesseract。无需登录任何特定 AI 平台。

## 接手陌生模型或自研框架

先查看 docs workflow，按最早缺失的证据执行，不必一次跑完上面的示例。允许读取权重文件头时，给 start 加 --headers。implementation.checks 按架构列出核对项，sites 列出候选位置。用 engine-map --project . 查看详情。用 checkpoint --model 目录 --shapes 取得供本机核对的存储布局。根据真实调用方修改代码、执行项目测试并验证回退。不要从可见硬件推断操作权限。

设备与运行时不明确时查看 docs backends。昇腾专项用 docs ascend。capacity --template 可生成每卡容量估算模板，timeline --trace trace.json 复核短时间线的重合区间。compare --demo-bracket 展示如何识别前后基线的波动。多轮实验通过 progress --run trial01 查看下一步，实际记录命令见 docs workflow。不同任务使用不同标识。执行者负责核实证据与恢复环境。

只有远程服务器、没有项目时，在获准访问的目标环境运行 environment-info，按 docs backends 核对实际设备、服务归属与可用资源。显存占用、请求活动和可分配资源要分别核实。没有源码时不要把工具目录当成待测项目。

lab --demo --summary zh 复现缓存错误并给出简短结果，英文用 en。去掉 --summary zh 可读取完整 JSON 与示例计时。合成实验只能验证流程。

## 图片与文档

有图片、截图、扫描件、PDF 或 Office 任务时先查 docs multimodal。只处理明确提供的本地文件。默认不导出原文或上传图片。按需用 page-probe 文件、office-probe 文件检查结构。vision-probe --model 模型名 --image page.png --prompt '图中数字是什么' 默认只准备请求。已获本机测试权限后才加 --send。分别报告文件处理、视觉编码与服务答复，核对小字、表格、跨页来源、多图顺序、缓存错配。没有标准答案就不声称正确率。

start 可用 --hardware 910b3 --features image,pdf 声明实际条件。device-cases --hardware 910b3 查具体设备，--modality ocr 查文档实验。vendor_only 意味着只匹配厂商，support 为接入资料。公开结果不计入本地成绩。禁止用别的卡型或纯文本结果顶替图文实测。

## 实跑时核对的证据

- 从 implementation.model_sites 追踪模型家族的真实加载器，核验位置编码、通道布局和词表。静态命中不能代替真实前向。
- 遇到 MoE 模型，核实 implementation.expert_audit 的声明和实际路由层。按 docs routes 用 check-routes 比对相同位置的专家集合、选中顺序和归一化后权重，并在批次换序后复核。转换为 GGUF 时查 docs gguf，用 gguf-info 核验布局及支持的配置字段。
- 复用前缀时，对比整段重算、单 token 和多 token 追加。核实混合层的实际状态后，用 cache-plan 从配置和独立请求清单生成必查项，再用 check-trace --coverage 核对两份采样。命令见 docs numerics。分开测首次建立、命中、复制和未命中的代价。
- 用 baseline --template 记录原始、推荐和其他可比构建的调优结果。用 baseline --check tuning.json --plan plan.json 防止使用较弱的基线。按每轮前后较快对照汇报，保留各轮漂移与延迟变化。
- 用相同客户端和选项跑对照。probe 与 arrival 可用 --require-token-ids 核验已有增量 ID，或用 --return-token-ids 向兼容接口显式请求。查 docs probe 核对输入回传和客户端 TPOT 样本量。没有 ID 就按文本核对。默认拒绝纯空白，只为诊断有效计算量时明确加 --diagnose-whitespace，并标出无效回答。检查自然输出是否全部触顶。
- 有时限时用 service-report 分开看按时完成和按时答对。没有评分时按时答对数未知，失败仍占全部请求的分母。
- 登记 holdout 和 regressed 需要冻结清单与本次构建绑定的证明。用 docs holdout 核对防止重用验收数据的范围。

## 用实测决定下一轮

先用 autotune --cpu-lab 跑本地合成权重，观察缓存隔离失败和真实 CPU 计时如何改变决策。autotune --demo 只演示分支。用户项目采用 docs autotune 里的流程。先核实基线，CPU 时间线用 profile-trace 读取并通过 --source-map 关联 start JSON。按 implementation.kernels 的调用点、循环形态和验证建议核实真实路径，编写可回退的候选和边界测试。设备侧用 device-cases --plan --profile 选择验证项。

根据实现和约束生成有界参数表。按 operation 标明命中的算子，确认能安全共用且值得测试的参数对列入 interactions。按 next_trial 交替测量。复测时合并首轮证据并检查顺序、噪声和汇总指标。使用已审查的隔离适配器时，--runner 可连续执行并保留历史。中断后先复核实例与恢复状态。升级决策策略后另建状态，独立验收另做。

图文和 PDF 用 media-report 核对完整流程，默认仅本地准备。用 report 生成中英文离线 HTML，具体参数见 docs profiling、docs multimodal、docs report。

## 优化步骤

1. **确认范围**。读取项目说明和实际启动配置，核对模型修订、架构、分词器、精度、并行方式、后端版本、设备分配与允许的实验范围。区分声明和已生效值。只评审材料时不运行压测。私有样本与凭据留在本地。
2. **适配新架构**。从现有入口追到注册、权重加载、分片、前向、缓存和服务调度。先跑通最小单请求，检查权重形状与切分，再上多卡。缺算子时先用参考实现验证一层。可查 discovery、porting。
3. **排查错误**。固定模板、输入 token、参考前缀和解码参数，定位首次数值偏差。检查 KV、卷积和递归状态。覆盖换序、长短混批、请求取消和槽位复用。分别验证输出一致性与逐题正确性。先修错再测速。可查 numerics。
4. **建立对照**。记录硬件、软件、真实工作量和当前稳定版。调优题与未参与选参的验收题分开。同工作量回放看吞吐，服务自然输出看每秒答对数、失败、首段和全程等待。交替跑基线和候选，保留失败与波动。可查 benchmark、holdout。
5. **实测选方案**。区分 Prefill、Decode、跨卡通信、客户端等待与服务端排队。依据当前热点尝试可回退的小改动。旧项目的成败只提供线索。按需查官方配置和对应版本实现，不能联网就标记未核实。可查 optimization、transfer、extensions。
6. **持续改进**。与当前最佳版比较增量，与起点比较累计收益。只保留可复现且符合质量与资源约束的版本，重测下一个瓶颈。若不同指标冲突，列出实测取舍。不要默认开启量化、推测解码或降低质量。资源用完、没有依据充分的新实验、被阻塞或用户要求结束时收尾。
7. **服务复核**。按需要再测稳定到达和突发流量，分开统计客户端排队、可见首段、流式卡顿、失败及答对率。未明确服务时限时只报测量值。隔离实验，未获授权不替换线上服务。可查 arrival、probe、service。
8. **交接**。用用户的语言总结实测范围、变动、证据、失败项、最佳可靠版本、回退和下一步。将可复用记录保存在用户项目允许的位置。无设备时明确区分建议、合成测试和真机结论。

## 可选的项目入口

在项目根目录运行 python3 inference_agent.py install --agent claude --dry-run 可预览。需要安装时去掉 --dry-run。将 claude 换为 gemini、opencode、codex 或 agents 可选其他目录。已有同名目录不会被覆盖。同一项目通常只需选择一个适配位置。没有技能发现机制时，直接把这份指南和工具交给 Agent。
"""

def adapter():
    return (f"---\nname: {SLUG}\n"
            'description: "Port LLM inference engines, debug generations, optimize GPU/NPU serving and compare benchmarks. 用于国产加速卡、大模型及多模态推理适配、图片和文档性能优化、错答定位和服务测试。"\n---\n\n'
            "在待测项目根目录操作。将下文命令中的 inference_agent.py 替换成与本入口同目录的脚本绝对路径。"
            "有命令权限先用 guide 查看说明，陌生项目用 docs workflow。仅复核材料时直接分析。"
            "已有本地入口时跳过安装步骤。\n\n"+GUIDE.split("## 可选的项目入口")[0])

def install(args):
    parser=argparse.ArgumentParser(description="Add a local project adapter. Never overwrite an existing directory.")
    parser.add_argument("--agent",required=True,choices=sorted(PLATFORMS))
    parser.add_argument("--project",type=Path,default=Path.cwd())
    parser.add_argument("--dry-run",action="store_true")
    opts=parser.parse_args(args)
    try:
        root=opts.project.expanduser().resolve(strict=True)
    except (OSError,RuntimeError):
        parser.error("Cannot open --project. 请将 --project 换成实际存在且可访问的项目目录。")
    if not root.is_dir():
        parser.error("--project must be a directory. 请指定项目目录。")
    dest=root/PLATFORMS[opts.agent]/"skills"/SLUG
    for part in (dest.parent.parent,dest.parent,dest):
        if part.is_symlink() or not part.resolve().is_relative_to(root):
            parser.error("Refusing a linked installation path. 请使用无符号链接的项目入口。")
        if part.exists() and not part.is_dir():
            parser.error("A file blocks the installation path. 安装路径与已有文件冲突。")
    if dest.exists():
        parser.error("Already installed or directory exists. 已有同名目录，未覆盖。")
    if not opts.dry_run:
        # Only these two files in a new directory. No project configuration is changed.
        try:
            source=Path(__file__).read_bytes()
            dest.mkdir(parents=True,exist_ok=False)
        except OSError:
            parser.error("Cannot create the adapter. 请检查安装目录与写入权限。")
        created=[]
        try:
            for file,content in ((dest/PROGRAM,source),(dest/"SKILL.md",adapter().encode("utf-8"))):
                with file.open("xb") as f:
                    created.append(file)
                    f.write(content)
        except OSError:
            # Only remove files that this invocation created, never a pre-existing entry.
            try:
                for file in created:
                    file.unlink(missing_ok=True)
                dest.rmdir()
            except OSError:
                parser.error("Incomplete install. 写入失败，请检查项目中的残留文件。")
            parser.error("Install failed. 请检查可用空间和项目目录权限。")
    print(json.dumps(dict(directory=str(dest),files=["SKILL.md",PROGRAM],written=not opts.dry_run),ensure_ascii=False))
    return 0

def run_tool(command,args):
    # Unpack only the helper source files and built-in experiment data, never user files.
    with TemporaryDirectory(prefix="inference-tools-") as d:
        root=Path(d)
        for name,body in CONTENT.items():
            if not re.fullmatch(r"(scripts/[a-z_]+\.py|assets/devices\.json|assets/extensions/[a-z0-9-]+\.json)",name):
                continue
            out=root/name
            out.parent.mkdir(parents=True,exist_ok=True)
            out.write_text(body,encoding="utf-8")
        path=root/"scripts"/(command+".py")
        env=dict(os.environ,PYTHONUTF8="1",PYTHONIOENCODING="utf-8")
        env.pop("PYTHONPATH",None)
        if command not in ("arrival","probe","vision_probe","media_report"):
            env.pop("LLM_PROBE_KEY",None)
        return subprocess.run([sys.executable,"-B",str(path),*args],env=env).returncode

def launch(argv):
    if os.name=="nt" and hasattr(sys.stdout,"reconfigure") and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    if sys.version_info<(3,10):
        raise SystemExit("需要 Python 3.10 或更高版本")
    command,*rest=argv or ["--help"]
    if command=="guide":
        print(GUIDE)
        return 0
    if command=="docs":
        if not rest:
            print(" ".join(TOPICS))
        elif len(rest)==1 and rest[0] in TOPICS:
            print(CONTENT["docs/"+rest[0]])
        else:
            raise SystemExit("请用 docs 列出可用主题")
        return 0
    if command=="install":
        return install(rest)
    name=command.replace("-","_")
    if name=="check":
        name="self_check"
    if name in TOOLS:
        return run_tool(name,rest)
    if command not in ("-h","--help"):
        raise SystemExit("未知命令，请使用 --help 查看选项")
    print(__doc__)
    print("guide | docs [topic] | install --agent NAME [--dry-run] | check")
    print(" | ".join(x.replace("_","-") for x in TOOLS if x!="self_check"))
    return 0

CONTENT = None  # embedded at build time

# SOURCE BUILDER
def snapshot():
    root=Path(__file__).resolve().parents[1]
    files={}
    def read(relative):
        file=root/relative
        if file.is_symlink() or not file.resolve().is_relative_to(root):
            raise ValueError("unexpected linked file")
        return file.read_text(encoding="utf-8")
    for tool in TOOLS:
        source="scripts/"+tool+".py"
        files[source]=read(source)
    for topic in TOPICS:
        text=read("references/"+topic+".md")
        text=re.sub(r'python3(?: -B)? "?(?:\$SKILL_DIR/)?scripts/([a-z_]+)\.py"?',
                    lambda m:"python3 inference_agent.py "+m[1].replace("_","-"),text)
        text=re.sub(r'\[([^\]]+)\]\(([a-z]+)\.md\)',
                    lambda m:m[1]+(" (`docs "+m[2]+"`)" if m[2] in TOPICS else ""),text)
        text=re.sub(r'[^。\n]*SKILL_DIR[^。\n]*。', '', text)
        text=text.replace("在 Skill 目录","在项目根目录").replace("从 Skill 目录","从项目根目录")
        text=re.sub(r'\[([^\]]+)\]\(\.\./assets/extensions/([a-z0-9-]+)\.json\)',
                    lambda m:m[1]+" (`"+m[2]+"`)",text)
        text=text.replace("`assets/extensions/*.json`","经验条目")
        for tool in TOOLS:
            text=re.sub(r'(?<![a-z_])(?:scripts/)?'+tool+r'\.py\b',
                        "inference_agent.py "+tool.replace("_","-"),text)
        if topic=="extensions":
            text=text.replace("## 现有例子","## 现有例子\n\n用 `python3 inference_agent.py extensions --show ID` 查看下表中某个条目。将 ID 换为括号内的名称。")
        files["docs/"+topic]=text
    files["assets/devices.json"]=read("assets/devices.json")
    for f in sorted((root/"assets"/"extensions").glob("*.json")):
        if not re.fullmatch(r"[a-z0-9-]+\.json",f.name):
            raise ValueError("invalid extension filename")
        rel=f.relative_to(root).as_posix()
        raw=read(rel)
        if not json.loads(raw).get("draft",False):
            files[rel]=raw
    return files

def build(argv):
    p=argparse.ArgumentParser(description="Build a standalone provider-neutral CLI from the maintained utilities")
    p.add_argument("action",choices=["build"])
    p.add_argument("--out",required=True,type=Path)
    opts=p.parse_args(argv)
    if opts.out.suffix!=".py":
        p.error("输出文件需使用 .py 扩展名")
    files=snapshot()
    code=Path(__file__).read_text(encoding="utf-8").split("# SOURCE BUILDER")[0]
    body="{\n"+"".join(repr(k)+": (\n"+"".join("    "+repr(line)+"\n" for line in v.splitlines(keepends=True))+"),\n" for k,v in files.items())+"}"
    code=code.replace("CONTENT = None  # embedded at build time","CONTENT = "+body)
    code+='\nif __name__=="__main__":\n    sys.exit(launch(sys.argv[1:]))\n'
    compile(code,str(opts.out),"exec")
    with opts.out.open("x",encoding="utf-8",newline="\n") as f:
        f.write(code)
    print(f"Exported {len(TOOLS)} commands, {len(TOPICS)} guides, {len(files)-len(TOOLS)-len(TOPICS)-1} extensions and {len(json.loads(files['assets/devices.json']))} device records.")

if __name__=="__main__":
    build(sys.argv[1:])
