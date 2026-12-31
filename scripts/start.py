#!/usr/bin/env python3
"""Discover local inference inputs. No target imports or service operations. Only --save-config writes a new local file."""
import argparse
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import baseline
import environment_info
import device_cases
import engine_map
import checkpoint
import gguf_info
import extensions
import inspect_model as model_info

GOALS = {"inspect":"只看现状", "port":"仅接入模型并验证", "diagnose":"排查异常",
         "optimize":"适配并优化性能", "benchmark":"对比测速"}
FOCUS = {"throughput":"同时接待更多人，提高总吞吐", "first":"让回答更早开始", "tail":"减少慢请求的等待", "quality":"先解决答错或不稳定"}
EXT_FIELDS = ("model_id","engine","hardware","engine_version","model_revision")
KEYS = {*EXT_FIELDS,"features","goal","focus","model","framework","precision","tp","concurrency",
        "no_quantization","no_speculative","max_running"}
MARKERS = {"pyproject.toml","CMakeLists.txt","setup.py","Cargo.toml","go.mod"}
SKIP = model_info.SKIP | {"assets","docs","tests","test","examples","fixtures","site-packages"}
PROMPTS = {"goal":"要做什么", "focus":"优先改善什么（可直接回车，按实际瓶颈优化）", "model":"选哪个模型或输入模型目录",
           "framework":"选哪个推理框架或输入源码目录", "concurrency":"希望测哪些并发档（如 1,8,32）"}


def validate(d):
    if not set(d) <= KEYS:
        raise ValueError("有未知字段，支持 " + ", ".join(sorted(KEYS)))
    for k,v in d.items():
        if k in ("tp","max_running"):
            ok = type(v) is int and v > 0
        elif k == "concurrency":
            ok = (isinstance(v,list) and v and all(type(i) is int and i>0 for i in v)
                  and len(set(v)) == len(v))
        elif k == "features":
            ok = (isinstance(v,list) and 0 < len(v) <= 64 and all(model_info.safe(i) for i in v)
                  and len(set(i.lower() for i in v)) == len(v))
        elif k in EXT_FIELDS:
            ok = bool(model_info.safe(v))
        elif k.startswith("no_"):
            ok = type(v) is bool
        else:
            ok = isinstance(v,str) and bool(v.strip())
            if ok and k in ("goal","focus"):
                ok = v in (GOALS if k=="goal" else FOCUS)
            if ok and k == "precision":
                ok = bool(re.fullmatch(r"[a-zA-Z0-9_.+-]{1,24}",v))
        if not ok:
            raise ValueError("字段无效 " + k)


def discover(project, headers=False):
    """Only auto-pick a unique candidate in the bounded project tree."""
    models, roots, queue = [], [], [project]
    loose=set()
    budget, partial = 5000, False
    binary_budget = 32
    while queue and budget>0:
        p = queue.pop(0)
        depth = len(p.relative_to(project).parts)
        files = set()
        try:
            with os.scandir(p) as it:
                for ent in it:
                    budget -= 1
                    if budget <= 0:
                        partial = True
                        break
                    name = ent.name
                    if name.startswith(".") or name in SKIP:
                        continue
                    if ent.is_symlink():
                        if name.lower().endswith(".bin"):
                            files.add(name)  # Never infer uniqueness by dropping a linked sibling.
                        continue
                    if name.lower().endswith(".bin") and not ent.is_file(follow_symlinks=False):
                        files.add(name)
                    if ent.is_dir(follow_symlinks=False) and depth < 5:
                        if not re.search(r"[\x00-\x1f]",name):
                            queue.append(p/name)
                    elif ent.is_file(follow_symlinks=False):
                        files.add(name)
            if "config.json" in files:
                try:
                    cfg = model_info.obj(p/"config.json", 2*model_info.MIB)
                    if any(cfg.get(k) for k in ("model_type","architectures","text_config")):
                        models.append(p)
                except (ValueError, OSError, RecursionError):
                    partial = True
            if any(name.lower().endswith(".gguf") for name in files) and p not in models:
                models.append(p)
            if ("config.json" not in files and p not in models and any(n.lower().endswith(".bin") for n in files)
                    and not any(n.lower().endswith(".safetensors") for n in files)):
                if headers:
                    if not binary_budget:
                        partial = True
                        continue
                    binary_budget -= 1
                binary = model_info.raw_candidate(p, files, headers)
                if binary and binary["selection"] in {"unverified", "single"}:
                    models.append(p)
            if depth <= 2 and files & MARKERS:
                roots.append(p)
            elif depth <= 2 and any(Path(name).suffix.lower() in engine_map.SOURCE for name in files):
                loose.add(p)
        except OSError:
            partial = True
    # A packaging file by itself does not establish that this is an inference engine.
    engines = []
    # Include source-only trees with no packaging marker. Keep siblings distinct.
    extra=[path for path in loose if not any(path.is_relative_to(p) or p.is_relative_to(path)
           for p in roots) and not any(parent in loose for parent in path.parents) and path not in models]
    roots.extend(extra)
    for p in sorted(roots or [project])[:5]:
        # Ignore string literals and comments that happen to mention common engine APIs.
        roles=engine_map.scan(p)["roles"]
        found={k for k,v in roles.items() if v["candidates"]}
        if len(found)>=2 and found & {"loading","state","attention","registration","sharding"}:
            engines.append(p)
    engines=[p for p in engines if not any(baseline.same_binding(a,p) for a in engines)]
    return {"model":sorted(models), "framework":engines}, partial or len(roots)>5


def runtime_hints(project, models):
    """Read only small allowlisted JSON config files. Never use their paths as instructions."""
    found = {}
    references = {}
    fields = {"tp": ("tp","tensor_parallel_size","tp_size"),
              "max_running": ("max_running","max_num_seqs","max_running_requests"),
              "precision": ("dtype","precision"), "concurrency": ("concurrency","concurrencies")}
    for name in ("serve_config.json","engine_config.json","inference_config.json"):
        try:
            cfg=model_info.obj(project/name,256*1024)
        except (OSError,ValueError,RecursionError):
            continue
        for field in ("model", "model_path", "model_dir", "model_name_or_path"):
            if isinstance(cfg.get(field), str) and cfg[field]:
                # Never follow a path from a project file. Match discovered directories only.
                actual = project / cfg[field]
                references[name+"."+field] = next(
                    (m.relative_to(project).as_posix() for m in models if m == actual),None)
        for key,aliases in fields.items():
            for alias in aliases:
                if alias not in cfg:
                    continue
                v=cfg[alias]
                if key=="concurrency" and type(v) is int:
                    v=[v]
                try:
                    validate({key:v})
                    if key=="precision" and v.lower() not in {
                            "bf16","bfloat16","fp16","float16","float32","fp32","auto","int8","fp8","float8","int4",
                            "nvfp4","q4_k_m","q4_k_s","q4_0","w8a8"}:
                        continue
                    if key=="concurrency" and len(v)>32:
                        continue
                except ValueError:
                    continue
                found.setdefault(key,[]).append(dict(source=name+"."+alias,value=v))
    return found,references


def directory(base, raw):
    p = base / Path(raw).expanduser()
    if p.is_symlink() or not p.is_dir():
        raise ValueError("目录不存在、不可读或为符号链接")
    p = p.resolve()
    if p in {Path(p.anchor),Path.home().resolve()}:
        raise ValueError("请指定具体项目子目录")
    return p


def number_list(s):
    return [int(i.strip()) for i in s.replace("，",",").split(",")]


def request(k, options, ask, questions):
    if not ask:
        questions.append(dict(field=k, question=PROMPTS[k], choices=options))
        return None
    print(PROMPTS[k], file=sys.stderr)
    for n,(key,label) in enumerate(options.items(),1):
        print(f"  {n}. {label}",file=sys.stderr)
    for _ in range(3):
        print("输入编号或值，直接回车可暂时跳过 >", end=" ",file=sys.stderr,flush=True)
        val = sys.stdin.readline().strip()
        if val.lower() in ("","不确定","不知道","先诊断","skip","?"):
            break
        if val.isdecimal() and len(val)<6 and 1 <= int(val) <= len(options):
            return list(options)[int(val)-1]
        if val in options.values():
            return next(k for k,v in options.items() if v==val)
        try:
            v = number_list(val) if k=="concurrency" else val
            validate({k:v})
            return v
        except ValueError:
            print("未识别，请重试。",file=sys.stderr)
    questions.append(dict(field=k, question=PROMPTS[k], choices=options))
    return None


def tag(value):
    """Only simple exact identifiers leave the source metadata."""
    if model_info.safe(value) and value.lower() not in {"auto","unknown","none","null","todo"}:
        return value.lower()
    return None


def framework_meta(folder):
    if folder is None:
        return {}
    try:
        import tomllib
        data = model_info.read(folder/"pyproject.toml", 256*1024)
        project = tomllib.loads(data.decode("utf-8")).get("project")
        if isinstance(project,dict):
            return {k: tag(project.get(k)) for k in ("name","version")}
    except (ImportError, OSError, RecursionError, ValueError):
        pass  # Python 3.10 lacks tomllib. Never evaluate target build scripts.
    return {}


def extension_context(project, cfg, paths, info, hints, links, notes):
    """Static hints are only for selecting experiments, never proof of runtime support."""
    explicit, observed, conflicts = {}, {}, set()
    for key in (*EXT_FIELDS, "precision"):
        v=tag(cfg.get(key))
        if v:
            explicit["model" if key=="model_id" else key]=v
    for key in ("tp","concurrency"):
        if key in cfg:
            explicit[key]=cfg[key]
    labels=sorted({tag(v) for v in cfg.get("features",[]) if tag(v)})
    # Explicit workload tags, never inferred from files in the private project.
    if set(labels)&{"multi_image","vl","vision"} and "image" not in labels:
        labels=sorted(labels+["image"])
    if set(labels)&{"docx","xlsx","pptx"} and "office" not in labels:
        labels=sorted(labels+["office"])
    if labels:
        explicit["features"]=labels

    model, engine = paths.get("model"), paths.get("framework")
    if model:
        name=tag(model.name)
        if name and name not in {"model","models","weights","checkpoint","ckpt","snapshots"}:
            observed["model"]=name
        if links and any(not link or project/link != model for link in links.values()):
            conflicts.add("model")
    meta=framework_meta(engine)
    if meta.get("name"):
        observed["engine"]=meta["name"]
        if meta.get("version"):
            observed["engine_version"]=meta["version"]
    elif engine and engine != project:
        name=tag(engine.name)
        if name and name not in {"engine","framework","src","backend","inference"}:
            observed["engine"]=name

    outer=info.get("config",{})
    inner=info.get("text_config",{})
    mt=tag(outer.get("model_type")) or tag(inner.get("model_type"))
    if mt:
        observed["model_type"]=mt
    arch=outer.get("architectures") or inner.get("architectures",[])
    if len(arch)==1 and tag(arch[0]):
        observed["architecture"]=tag(arch[0])
    # Keep exact declared layer names only. Linear attention alone does not imply GDN.
    layers={tag(x) for block in (outer,inner) for x in block.get("layer_types",{}) if tag(x)}
    if layers:
        observed["features"]=sorted(layers)
    for key in ("tp","precision"):
        values={x["value"] for x in hints.get(key,[])}
        if key=="precision":
            values.update(block.get(k) for block in (outer,inner) for k in ("dtype","torch_dtype"))
            values={v for v in values if tag(v)}
            values={extensions.norm("precision",v) for v in values}
            if key in explicit:
                explicit[key]=extensions.norm(key,explicit[key])
        if len(values)>1:
            conflicts.add(key)
        elif values:
            observed[key]=next(iter(values))
    for source in (observed,explicit):
        if "engine" in source:
            source["engine"]=extensions.norm("engine",source["engine"])
    # A basename is weak evidence and may be an arbitrary alias. Explicit IDs take priority.
    for key in ("tp","precision","engine","engine_version"):
        if key=="engine" and not meta.get("name"):
            continue
        if key in observed and key in explicit and observed[key]!=explicit[key]:
            conflicts.add(key)
    if "engine" in conflicts:
        conflicts.add("engine_version")
    if "model" in conflicts:
        conflicts.add("model_revision")
    if conflicts:
        notes.append("扩展匹配忽略冲突字段 " + "、".join(sorted(conflicts)) + "，请对照实际运行配置。")
    matched={k:v for k,v in (observed|explicit).items() if k not in conflicts}
    if layers or labels:
        matched["features"]=sorted(layers.union(labels))
    return dict(explicit=explicit, observed=observed, matched=matched, conflicts=sorted(conflicts))


def position_audit(outer,inner,constants):
    """Only compare explicit values. A source literal can be an unused default."""
    blocks=[inner] if inner is outer else [inner,outer]
    for cfg in list(blocks):
        for name in ("rope_scaling","rope_parameters"):
            value=cfg.get(name)
            if isinstance(value,dict):
                blocks.append(value)
                blocks.extend(x for x in value.values() if isinstance(x,dict))
    bases=sorted({b[k] for b in blocks for k in ("rope_theta","rotary_emb_base") if k in b})
    layouts=sorted({b[k] for b in blocks for k in ("rope_interleaved","rotary_interleaved") if k in b})
    mrope_layouts=sorted({b["mrope_interleaved"] for b in blocks if "mrope_interleaved" in b})
    hints=[v for v in constants if bases and v["value"] not in bases]
    return dict(declared_theta=bases,declared_interleaved=layouts,declared_mrope_interleaved=mrope_layouts,
                source_constants=constants,
                possible_mismatches=hints,runtime_verified=False)


def expert_audit(config, blockers):
    """Keep routing, total, rank-local and shared counts separate."""
    groups = {"routed": ("n_routed_experts", "num_routed_experts"),
              "unspecified": ("num_experts", "moe_num_experts"),
              "local": ("num_local_experts",),
              "shared": ("n_shared_experts", "num_shared_experts"),
              "top_k": model_info.EXPERT_K}
    fields = {}
    for scope, names in groups.items():
        values = {k: config[k] for k in names if k in config}
        if values:
            fields[scope] = values
        if len(set(values.values())) > 1:
            blockers.append("专家字段声明不一致，核对当前加载器采用的值和作用域 " + "、".join(values))
    if not any(any(group.values()) for group in fields.values()) and not config.get("shared_expert_intermediate_size"):
        return None
    # A shared branch or a local shard never changes the global top-k bound.
    k = set(fields.get("top_k", {}).values())
    width = set(fields.get("routed", fields.get("unspecified", {})).values())
    if len(k) == len(width) == 1 and max(k) > max(width):
        blockers.append("top-k 超过声明的专家数量，核实可路由专家总数及适用层。共享专家不应补入候选集合。")
    return dict(declarations=fields, sparse_execution_verified=False)


def implementation_route(info, paths, cfg, facts, env, vendor_hint=None):
    """Static roadmap for a new backend. Deliberately no support or readiness inference."""
    outer=info.get("config",{})
    inner=info.get("text_config",{}) or outer
    layers=inner.get("layer_types",{})
    layer_names=" ".join(layers).lower()
    tp=facts.get("tp")
    checks=[]
    blockers=[]
    def add(role, signal, test):
        checks.append(dict(role=role, signal=signal, prove=test))
    raw = info.get("raw_checkpoint", {})
    if raw.get("selection") == "single":
        inner = {**raw["dimensions"], **inner}
        blockers.append("二进制头与 llama2.c 旧版布局相符。核实加载器、词表、共享输出头及实际计算精度。")
    elif raw.get("selection") == "conflict":
        blockers.append("二进制布局与模型配置冲突。核实权重来源、配置版本和加载器，勿合并推断。")
    elif not outer:
        blockers.append("缺少可解析的模型配置，先从目标加载器确认架构与输入。")
    if not paths.get("framework"):
        blockers.append("缺少框架根目录。可先验证模型配置与参考，不能定位真实调用链。")
    add("registration","模型入口","按实际配置构造模型，对照被选中的类、处理器及能力。")
    add("loading","权重与词表","核对文件格式、存储精度、实际加载类型、逐键去向及切片。分别核验词表顺序、特殊 ID、停止条件和逐位置分数。")
    if inner.get("model_type")=="gpt2":
        add("loading","学习式绝对位置和 Conv1D","核验 WPE 的位置索引和 Conv1D 矩阵方向。区分掩码缓冲与参数，按配置核对 GELU 变体。")
    ties={b["tie_word_embeddings"] for b in (inner,outer) if "tie_word_embeddings" in b}
    if len(ties)>1:
        blockers.append("嵌入权重共享声明冲突，查文本配置和加载器的实际选择。")
    if True in ties:
        add("loading","共享嵌入","核对共享参数的别名、词表分片和输出头，防止重复写入。")
    elif False in ties:
        add("loading","独立输出头","核对输出头与输入嵌入分别加载，验证各自的值。")
    else:
        add("loading","共享关系未声明","查模型实现、参数别名及输出头缺省规则，不能从键缺失推断共享。")
    if any(b.get("alias_conflicts") for b in (inner,outer)):
        blockers.append("模型维度声明与别名冲突，核对加载器实际采用的参数。")
    media=set(facts.get("features",[]))
    if outer.get("vision_declared") or media & {"vision","image","vl","multimodal","multi_image"}:
        add("forward","视觉配置","按 multimodal 指南核对任务是否走视觉入口。验证图像次序、像素、图块、位置和掩码，测视觉编码与缓存隔离。")
    if media & {"pdf","ocr","document","office","docx","xlsx","pptx"}:
        add("forward","文档入口","按 multimodal 指南先对照页码与单元格，保留图表和扫描件，分开测解析、OCR、图文推理及每秒答对数。")
    order=inner.get("layer_order",{})
    if inner.get("invalid_layer_types"):
        blockers.append("层列表为空或格式无法核验，先查原始配置和加载器实际层序。")
    if order and inner.get("num_hidden_layers") and inner["num_hidden_layers"]!=order["count"]:
        blockers.append("层列表与声明层数冲突，查生成规则，不按比例补齐。")
    if "first_interval_mismatch" in order:
        i=order["first_interval_mismatch"]
        blockers.append(f"若每 {inner['full_attention_interval']} 层末尾为全注意力，显式层序从索引 {i}（从 0 起）开始不同。核实加载器采用的规则，不覆盖层列表。")
    if order.get("indices_truncated"):
        add("attention","层索引展示不全","从原始 layer_types 还原完整层序，按实际层号和类型核查。")
    if len(layers)>1 or inner.get("full_attention_interval"):
        add("attention","多种层或间隔配置","查真实层序，在每种相邻层交界处比对输入、输出、位置和有效状态。")
    if any(k in layer_names for k in ("linear","mamba","delta","recurrent","ssm","conv")) or any(
            inner.get(k) for k in ("mamba_d_state","linear_conv_kernel_dim","linear_num_key_heads",
                                   "linear_num_value_heads","linear_key_head_dim","linear_value_head_dim",
                                   "mamba_ssm_dtype")):
        add("state","疑似非 KV 状态","从实现核实卷积窗口、递归更新及状态精度。分别按层核实头数、头维与门控。对照整段与缓存后单个及多个 token 追加，再查换槽、取消及复用。确认卷积、GDN 和完整 KV 布局后可用 cache-plan 生成检查项。")
    if inner.get("attn_output_gate"):
        add("attention","注意力输出门控","按头核验投影的拆分顺序、门控配对与门控前后数值。")
    if inner.get("sliding_window"):
        add("attention","窗口配置","对窗口前一位、边界和越界续写分别核对位置、可见范围和缓存淘汰。")
    if inner.get("kv_lora_rank"):
        add("attention","低秩 KV 配置","核对潜变量、旋转分量和缓存布局。用展开参考对齐同前缀分数。")
    for block in ([inner] if inner is outer else [inner, outer]):
        if block.get("unverified_numeric_fields"):
            blockers.append("核实专家或缩放字段的类型与取值 " + "、".join(block["unverified_numeric_fields"]))
    if any(k in b for k in model_info.SCALES for b in (inner, outer)):
        add("forward","缩放系数","对照嵌入、注意力分数、残差分支、路由权重和输出分数的缩放位置、乘除方向与实际系数。检查转换时是否已折入权重。")
    experts = expert_audit(inner, blockers)
    if inner is not outer:
        for key in (*model_info.EXPERT_COUNTS, *model_info.EXPERT_K, *model_info.SCALES,
                    "router_pre_softmax", "norm_topk_prob", "scoring_func"):
            if key in inner and key in outer and inner[key] != outer[key]:
                blockers.append(f"外层与文本配置的 {key} 不同，核实加载器的取值。")
        if not experts:
            experts = expert_audit(outer, blockers)
            if experts:
                experts["source"] = "config"
                blockers.append("仅外层声明专家参数，核实是否适用于文本层。")
    if experts:
        add("forward","专家路由","从路由矩阵和实际执行核实全局可选专家数、每步 top-k 与共享分支。区分本地和全局编号。用相同输入对齐入选 ID 与权重，核实 softmax 或 sigmoid、选择与归一化的先后顺序。")
        add("loading","专家 FFN","按专家编号核对门控与上投影的切分次序、下投影和加权回写。以算子实测确认跳过未选专家，不能用 top-k 比例推算加速。")
    q,k=inner.get("num_attention_heads"),inner.get("num_key_value_heads")
    if q and k and q!=k:
        add("sharding","查询头与 KV 头数量不同","按头编号还原映射。明确 KV 分割或复制和对应通信组。")
    if tp and tp>1:
        add("sharding","张量并行","用带标记的小张量核对每卡切片、拼接及门控通道对应。")
        if any(h and h%tp for h in (q,k)):
            add("sharding","头数不能均分","先查复制、非均匀切分或不支持分支，不能截断取整。")
        add("collectives","多卡","按通信前后分别与参考对齐。按 rank 关联到达顺序和等待。")
    if any(b.get("quantization_fields") for b in (outer,inner)):
        add("loading","量化相关字段","核查磁盘、计算及 KV 的实际精度。配置字段不证明已使用量化。")
        if cfg.get("no_quantization"):
            blockers.append("本次禁止量化，实测前核实未量化的原始权重与后端路径。")
    add("backend","设备分派","核对运行镜像实际加载的实现。分别验证常用形状、边界形状和回退。")
    add("scheduler","请求状态","用同一条请求做直调、混批、缩批补位对照，检查有效状态。")
    nodes=env.get("device_nodes",{})
    hw=facts.get("hardware","")
    hints=env.get("backend_hints",{})
    if "musa" in hints or vendor_hint=="摩尔线程":
        add("backend","摩尔线程线索","按 backends 指南核对 MUSA、设备映射和运行镜像。区分常驻显存、请求活动与可分配资源。")
    if "supa" in hints or vendor_hint=="壁仞":
        add("backend","壁仞线索","按 backends 指南核对实际卡型、SUPA 与引擎适配版本。同厂其他型号的吞吐不能代替本机测量。")
    if (facts.get("engine")=="vllm-ascend" or hw.startswith(("ascend","910","310p"))
        or nodes.get("ascend") or "torch-npu" in env["packages"] or "vllm-ascend" in env["packages"]
        or any(k.startswith(("ASCEND","NPU_")) for k in env["visible_counts"])):
        add("backend","有昇腾线索，需核实实际后端","按 ascend 指南核对 CANN、算子包、HCCL、图回放和设备绑定。")
    result=dict(evidence="static_plan",runtime_verified=False,verify_before_run=blockers,checks=checks)
    if experts:
        result["expert_audit"] = experts
    constants=[]
    if paths.get("framework"):
        result["build_audit"]=baseline.clues(paths["framework"])
        source=engine_map.scan(paths["framework"],model_type=outer.get("model_type"),
                               text_model_type=info.get("text_config",{}).get("model_type"))
        result["model_sites"]=source.get("model_sites",[])
        result["kernels"]=source.get("kernels",[])
        if result["model_sites"]:
            add("registration","匹配模型家族的声明","先从 model_sites 跟到实际转换和注册，再核对通用 sites，确认没有进入其他模型的实现。")
        constants=source["rope_constants"]
        result["scan_coverage"]=source["coverage"]
        result["sites"]={k:dict(status=v["status"],locations=v["candidates"][:2])
                         for k,v in source["roles"].items()}
    audit=position_audit(outer,inner,constants)
    if any(k.startswith(("rope_","rotary_","partial_rotary","mrope_")) and b[k] is not None
                        for b in (inner,outer) for k in b):
        result["position_audit"]=audit
        add("attention","旋转位置编码","查基数、旋转维度、缩放和 Q/K 分半或相邻配对。对齐非零位置的旋转前后值、有效 K 及逐位置 logits，核对前缀续写。")
        if audit["declared_mrope_interleaved"]:
            add("attention","多轴旋转位置编码","分开核对多轴频率分配和单头通道配对。检查文本入口实际传入的各轴位置。")
        if audit["possible_mismatches"]:
            v=audit["possible_mismatches"][0]
            blockers.append(f"RoPE 基数可能不符。模型声明 {audit['declared_theta']}，源码 {v['path']} 第 {v['line']} 行有 {v['value']}。核对运行时覆盖和分层配置，勿直接改值。")
    elif any("position_embedding_type" in b or "n_positions" in b for b in (inner,outer)):
        add("attention","位置编码","核实位置嵌入类型、索引起点、缓存续写偏移和位置上限。")
    if paths.get("model"):
        m=paths["model"]
        result["check_headers"]=raw.get("selection")=="unverified" or any(
            (m/name).is_file() and not (m/name).is_symlink()
            for name in ("model.safetensors","model.safetensors.index.json"))
    return result


def gguf_candidates(folder):
    """Only choose the unique direct, non-hidden regular GGUF file in a bounded scan."""
    single = None
    try:
        with os.scandir(folder) as entries:
            for i, entry in enumerate(entries):
                if i >= 5000:
                    return "incomplete", None
                if entry.name.startswith(".") or not entry.name.lower().endswith(".gguf"):
                    continue
                if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                    return "incomplete", None
                if single is not None:
                    return "ambiguous", None
                single = folder / entry.name
    except OSError:
        return "incomplete", None
    return ("single", single) if single else ("none", None)


def add_gguf(folder, info, notes, headers):
    status, path = gguf_candidates(folder)
    if status == "none":
        return False
    entry = info["gguf"] = dict(selection=status, runtime_verified=False)
    if not path:
        notes.append("GGUF 文件不唯一或目录扫描不完整。确认分片及目标文件后单独检查。")
    elif not headers:
        notes.append("模型目录检测到单个 GGUF 文件。可用 --headers 核对头部和配置。")
    else:
        cfg = None
        if (folder/"config.json").exists():
            try:
                cfg = model_info.obj(folder/"config.json", 2*model_info.MIB)
            except (OSError, ValueError, RecursionError):
                notes.append("无法读取配置，GGUF 只核验文件布局。")
        try:
            result = entry["header"] = gguf_info.inspect(path, cfg)
        except (OSError, ValueError, RecursionError, OverflowError):
            entry["status"] = "unverified"
            notes.append("不能验证 GGUF 文件，核实版本、分片和文件范围。")
        else:
            if not result["ranges_verified"]:
                notes.append("含尚未核验完整范围的 GGUF 类型，核对实际加载器。")
            if (result.get("config_audit") or {}).get("status") == "different":
                notes.append("GGUF 字段与源配置不一致，先查转换器和部署覆盖项。")
    return True


def collect(project, settings, ask=False, headers=False):
    validate(settings)
    cfg = settings.copy()
    questions, notes, paths, selection = [], [], {}, {}
    choices, partial = discover(project, headers=headers and "model" not in cfg)
    hints,links=runtime_hints(project,choices["model"])
    match = next(iter(links.values())) if links and len(set(links.values()))==1 else None
    if links and not match:
        notes.append("启动配置中的模型路径没有唯一匹配，需核实实际使用的权重。")
    if match and "model" in cfg and project/cfg["model"] != project/match:
        notes.append("指定模型与项目中的启动配置不同，分开记录目标和当前服务。")
    projected=cfg.copy()
    for k,values in hints.items():
        observed=values[0]["value"]
        if any(row["value"]!=observed for row in values) or (k in cfg and cfg[k]!=observed):
            notes.append(f"{k} 的配置线索存在差异，运行前检查实际启动参数。")
        elif k not in cfg:
            projected[k]=observed
        if k=="concurrency" and k not in cfg:
            notes.append("发现历史并发设置，仅作提示。按本次用户目标确定测试负载。")
    if partial:
        notes.append("部分项目文件未能检查，自动候选可能不全。")
    if "goal" not in cfg:
        cfg["goal"] = request("goal",GOALS,ask,questions)
    goal = cfg.get("goal")
    for key in ("model","framework"):
        options = {p.relative_to(project).as_posix(): p.relative_to(project).as_posix()
                   for p in choices[key][:8]}
        raw = cfg.pop(key,None)
        source = "explicit"
        if not raw and key=="model" and match:
            raw, source = match, "config_match"
        if not raw and len(choices[key]) == 1 and not partial and not (key=="model" and links):
            raw, source = next(iter(options)), "inferred"
        if not raw and goal not in ("inspect","benchmark",None):
            if ask and options:
                print(f"检测到 {len(choices[key])} 个候选目录。",file=sys.stderr)
            raw = request(key, options, ask, questions)
            source = "answer"
        if not raw:
            continue
        try:
            p = directory(project,raw)
        except (ValueError,OSError,RuntimeError):
            notes.append(f"{key} 目录不可用，请指定本机可读的真实目录。")
            questions.append(dict(field=key,question=PROMPTS[key],choices=options))
            continue
        paths[key] = p
        selection[key] = dict(source=source, path=p.relative_to(project).as_posix()
                              if p.is_relative_to(project) else "<explicit external directory>")
    if goal in ("optimize","benchmark"):
        for k,options in (("focus",FOCUS),("concurrency",{})):
            # A workload can be profiled before any objective is chosen.
            if k=="focus" and not ask:
                continue
            if k not in cfg:
                if ask and k=="concurrency" and k in projected:
                    print("已有并发线索",projected[k],"，按本次任务选择。",file=sys.stderr)
                v = request(k,options,ask,questions)
                if v is not None:
                    cfg[k]=v
    # A missing path stays absent. Never silently interpret it as the current directory.
    if "model" in paths or "framework" in paths:
        info = model_info.inspect(paths.get("model"),paths.get("framework"),headers=headers)
    else:
        info = {}
    declared = info.get("text_config",{})
    outer = info.get("config",{})
    raw = info.get("raw_checkpoint", {})
    if raw.get("selection") == "unverified":
        notes.append("仅发现 .bin 名称和大小线索。允许读取文件头时用 --headers 检查格式。")
    elif raw.get("selection") == "single":
        notes.append("仅核对 llama2.c 旧版布局的文件头和总字节数。模型身份和运行精度仍待验证。")
    elif raw:
        notes.append("无法唯一核验二进制权重，检查文件、分片、配置和加载器。")
    dtypes = {b.get("dtype") or b.get("torch_dtype") for b in (declared,outer)} - {None}
    norm = lambda s:extensions.norm("precision",s)
    if len({norm(x) for x in dtypes})>1 or ("precision" in cfg and any(
            norm(x)!=norm(cfg["precision"]) for x in dtypes)):
        notes.append("模型声明精度与其他设置有差异，核实加载路径和实际计算精度。")
    if cfg.get("no_quantization") and any(b.get("quantization_fields") for b in (outer,declared)):
        notes.append("检测到量化相关字段，必须核查权重和实际执行路径，不能直接按未量化计入。")
    projected.update(cfg)
    heads = declared.get("num_attention_heads") or outer.get("num_attention_heads")
    if not heads and raw.get("selection") == "single":
        heads = raw["dimensions"]["num_attention_heads"]
    if projected.get("tp") and (heads or 0)%projected["tp"]:
        notes.append("查询头数无法均分，核实是否支持该并行布局。")
    if projected.get("max_running") and max(projected.get("concurrency",[0]))>projected["max_running"]:
        notes.append("部分客户端并发高于单批上限，分别观察排队与设备实际批量。")
    context=extension_context(project, cfg, paths, info, hints, links, notes)
    recommendations=extensions.recommend(project,context["matched"],cfg)
    env=environment_info.detect()
    if not paths and goal in ("port","diagnose","optimize","benchmark"):
        notes.append("若只有服务器，先在目标运行环境执行 environment-info，按 backends 指南核实设备和现有服务。只有端点或日志时可直接复核，无需虚构源码路径。")
    device_evidence=device_cases.brief(context["matched"].get("hardware"))
    route=None
    if goal in ("port","diagnose","optimize"):
        route=implementation_route(info,paths,cfg,context["matched"],env,
                                   (device_evidence or {}).get("vendor_hint"))
    found_gguf = "model" in paths and add_gguf(paths["model"], info, notes, headers)
    if headers:
        if "model" in paths and ((not found_gguf and not raw) or any((paths["model"]/name).is_file()
                 for name in ("model.safetensors","model.safetensors.index.json"))):
            info["header_audit"]=checkpoint.audit(paths["model"])
            if info["header_audit"]["status"]!="verified_headers":
                notes.append("权重头未核验完整，检查布局、挂载和格式，不能据此宣告权重可用。")
        elif "model" not in paths:
            notes.append("没有唯一可读的模型目录，未检查权重头。")
    return dict(extension_facts=context, extensions=recommendations, implementation=route,
        device_evidence=device_evidence,
        requested=cfg, selected=selection, config_hints=hints, model_matches=links, candidates={
        k:[p.relative_to(project).as_posix() for p in v[:8]] for k,v in choices.items()},
        static=info, environment=env, questions=questions, notes=notes,
        runtime_verified=False, actions_executed=False)


def example(root):
    m, f = root/"models"/"toy", root/"engine"
    m.mkdir(parents=True)
    f.mkdir()
    (m/"config.json").write_text(json.dumps({"model_type":"toy","dtype":"bfloat16","num_attention_heads":8}))
    (f/"pyproject.toml").write_text("")
    (f/"engine.py").write_text("def load_weights(): pass\ndef forward(kv_cache): pass\n")
    return m


def self_test(root):
    m = example(root)
    r=collect(root,{"goal":"port"})
    assert set(r["selected"])=={"model","framework"} and not r["questions"]
    assert r["implementation"]["sites"]["loading"]["locations"]
    assert "header_audit" not in r["static"] and not collect(root,{"goal":"port"},headers=True)["static"]["header_audit"]["runtime_verified"]
    with TemporaryDirectory() as test:
        folder=Path(test)
        for hardware,vendor in (("S4000","摩尔线程"),("BR166C","壁仞")):
            scan=collect(folder,{"goal":"optimize","hardware":hardware})
            assert not scan["runtime_verified"] and not scan["selected"]
            assert any("environment-info" in note for note in scan["notes"])
            assert any(vendor in c["signal"] for c in scan["implementation"]["checks"])
        (folder/"x.gguf").write_bytes(b"GGUF")
        assert folder in discover(folder)[0]["model"]
        view={}
        assert add_gguf(folder,view,[],False) and "header" not in view["gguf"]
        assert add_gguf(folder,view,[],True) and view["gguf"]["status"]=="unverified"
        (folder/"y.gguf").touch()
        assert gguf_candidates(folder)==("ambiguous",None)
    hybrid=model_info.summarize({"layer_types":["linear_attention","full_attention"],"num_hidden_layers":3,
                                 "num_key_value_heads":2,"num_attention_heads":8,"n_routed_experts":4,
                                 "quantization_config":{},"vision_config":{}})
    plan=implementation_route({"config":hybrid},{},{"no_quantization":True},{"tp":4,"hardware":"910b"},
                              {"packages":{},"visible_counts":{}})
    assert hybrid["layer_order"]["first_change_indices"]==[1] and len(plan["verify_before_run"])==3
    assert {"state","sharding","attention","collectives","forward"} <= {v["role"] for v in plan["checks"]}
    assert "ascend" in plan["checks"][-1]["prove"]
    def route(**fields):
        return implementation_route({"config":{"model_type":"toy"}, "text_config":model_info.summarize(fields)},
                                    {}, {}, {}, {"packages":{}, "visible_counts":{}})
    granite = route(num_local_experts=32, num_experts_per_tok=8, attention_multiplier=0.015625)
    assert granite["expert_audit"] == dict(declarations={"local":{"num_local_experts":32},
            "top_k":{"num_experts_per_tok":8}}, sparse_execution_verified=False)
    assert {"专家 FFN","专家路由","缩放系数"} <= {x["signal"] for x in granite["checks"]}
    assert "expert_audit" not in route(top_k=30, logits_scaling=6)
    assert "expert_audit" not in route(n_shared_experts=0, num_experts=0)
    assert route(n_shared_experts=2)["expert_audit"]["declarations"] == {"shared":{"n_shared_experts":2}}
    discrepancy = implementation_route({"config":{"router_top_k":4}, "text_config":{"router_top_k":2}},
                                       {}, {}, {}, {"packages":{}, "visible_counts":{}})
    assert any("router_top_k" in x for x in discrepancy["verify_before_run"])
    assert len(route(num_local_experts=2,n_routed_experts=32,moe_top_k=8)["verify_before_run"]) == 1
    assert len(route(num_local_experts=2,router_top_k=8)["verify_before_run"]) == 1
    assert any("top-k" in x for x in route(n_routed_experts=4,n_shared_experts=8,
                                          num_experts_per_token=5)["verify_before_run"])
    assert any("不一致" in x for x in route(num_experts_per_tok=4,moe_top_k=2)["verify_before_run"])
    assert any("logits_scaling" in x for x in route(logits_scaling=0)["verify_before_run"])
    (root/"engine"/"family.py").write_text("class ToyLoader: pass\nclass ToyTextModel: pass\n")
    nested = dict(model_type="toy_text", layer_types=["full_attention","linear_attention"],
                  full_attention_interval=2, rope_parameters=dict(mrope_interleaved=True))
    (m/"config.json").write_text(json.dumps(dict(model_type="toy", text_config=nested)))
    report=collect(root,{"goal":"port"})
    dual=report["implementation"]
    assert [v["matched_configs"] for v in dual["model_sites"]]==[["config"],["config","text_config"]]
    assert dual["position_audit"]["declared_interleaved"]==[]
    assert dual["position_audit"]["declared_mrope_interleaved"]==[True]
    assert any("索引 0" in note for note in dual["verify_before_run"])
    assert report["extension_facts"]["matched"]["features"]==["full_attention","linear_attention"]
    (m/"config.json").write_text(json.dumps({"model_type":"toy","dtype":"bfloat16","num_attention_heads":8}))
    free=collect(root,{"goal":"optimize","concurrency":[1]})
    assert not free["questions"] and "focus" not in free["requested"]
    (root/"alt").mkdir()
    (root/"alt"/"config.json").write_text('{"architectures":["Other"]}')
    r=collect(root,{"goal":"optimize"})
    assert [q["field"] for q in r["questions"]]==["model","concurrency"]
    r=collect(root,{"goal":"port","model":"models/toy","tp":3,"precision":"fp16"})
    assert len(r["notes"])>=2 and not r["questions"]
    assert "precision" in r["extension_facts"]["conflicts"]
    assert "precision" not in r["extension_facts"]["matched"]
    assert not collect(root,{"goal":"inspect"})["questions"]
    assert collect(root,{"goal":"port","model":"missing"})["questions"][0]["field"]=="model"
    for config in ({"foo":"x"},{"tp":True},{"concurrency":[1,1]},{"no_quantization":"yes"}):
        try:
            validate(config)
        except ValueError:
            continue
        raise RuntimeError("invalid settings accepted")
    (root/"engine_config.json").write_text('{"tp_size":4,"max_num_seqs":32,"api_key":"ignore-me"}')
    r=collect(root,{"goal":"inspect","tp":2})
    assert r["config_hints"]["max_running"][0]["value"]==32 and "ignore-me" not in str(r)
    assert r["requested"]["tp"]==2 and r["notes"]
    (root/"serve_config.json").write_text('{"model_path":"./models/toy"}')
    r=collect(root,{"goal":"optimize","focus":"throughput","concurrency":[48]})
    assert r["selected"]["model"]["source"]=="config_match" and not r["questions"] and r["notes"]
    (root/"inference_config.json").write_text('{"model_dir":"../not-scanned"}')
    assert collect(root,{"goal":"port"})["questions"][0]["field"]=="model"
    assert "model" not in collect(root,{"goal":"port","model":"models/toy"})["extension_facts"]["matched"]
    (root/"inference_config.json").unlink()
    r=collect(root,{"goal":"port","engine":"Test-Engine","model_id":"test-model",
                    "features":["conv1d","gdn"],"hardware":"Card-X","concurrency":[1,4]})
    facts=r["extension_facts"]["matched"]
    assert facts["model"]=="test-model" and facts["engine"]=="test-engine"
    assert facts["features"]==["conv1d","gdn"] and facts["tp"]==4 and facts["concurrency"]==[1,4]
    assert r["device_evidence"]["scope"]=="unmatched"
    mixed=collect(root,{"goal":"optimize","hardware":"910b3","features":["multi_image","xlsx","pdf","ocr"]})
    assert mixed["device_evidence"]["scope"]=="device" and not mixed["device_evidence"]["verified_on_target"]
    assert {"image","office"}<=set(mixed["extension_facts"]["matched"]["features"])
    assert "vision-cache-identity" in {x["id"] for x in mixed["extensions"]["guards"]}
    assert {"vision-feature-cache","multi-image-order","office-location-audit","ocr-page-endpoint",
            "pdf-page-path"}<={x["id"] for x in mixed["extensions"]["candidates"]}
    assert facts["hardware"]=="card-x" and facts["precision"]=="bf16" and "extensions" in r
    assert r["extension_facts"]["observed"]["model"]=="toy"
    assert "hardware" not in collect(root,{"goal":"inspect"})["extension_facts"]["matched"]
    sample=root/"native"
    (sample/"model").mkdir(parents=True)
    (sample/"backend").mkdir()
    (sample/"model"/"config.json").write_text('{"model_type":"toy","rope_theta":100000,"rope_interleaved":false}')
    c=sample/"backend"/"run.c"
    c.write_text("void read_checkpoint();\nfloat* forward(){ k = state->key_cache; }\n"
                 "float freq=1.0f / powf(10000.0f, head_dim / head_size);\n")
    found=collect(sample,{"goal":"port"})
    assert found["selected"]["framework"]["path"]=="backend"
    native=found["implementation"]
    assert native["position_audit"]["declared_interleaved"]==[False]
    assert native["position_audit"]["possible_mismatches"][0]["line"]==3
    assert "RoPE" in native["verify_before_run"][0]
    assert not position_audit({},{"rope_theta":10000},[{"value":10000}])["possible_mismatches"]
    c.write_text("// read_checkpoint() forward() value_cache\nchar* decode(Tokenizer* t);\n")
    assert not discover(sample)[0]["framework"]
    print("PASS · local discovery, ambiguity, precedence, constraints, missing paths, extension evidence")


def show(r):
    g=r["requested"]
    print("本地检查完成。尚未加载权重、修改项目或运行推理。")
    print("任务",GOALS.get(g.get("goal"),"待选择"),"  优先项",FOCUS.get(g.get("focus"),"按现状判断"))
    for k,label in (("model","模型"),("framework","框架")):
        chosen=r["selected"].get(k)
        if chosen:
            path=chosen["path"]
            if path.startswith("<"):
                path="已指定外部目录"
            source={"config_match":"（启动配置匹配）","inferred":"（自动识别）"}.get(chosen["source"],"（已指定）")
            print(label,path,source)
        elif r["candidates"][k]:
            print(label+"候选","、".join(r["candidates"][k]))
    arch=r["static"].get("config",{})
    text=r["static"].get("text_config",{})
    if arch or text:
        print("模型声明",arch.get("model_type") or arch.get("architectures") or text.get("model_type","未知"),
              text.get("dtype") or text.get("torch_dtype") or arch.get("dtype") or arch.get("torch_dtype") or "精度待核实")
    captions={"tp":"张量并行度","precision":"精度","max_running":"最大同时运行数","concurrency":"并发档位",
              "no_speculative":"禁用推测解码","no_quantization":"禁止量化"}
    for k,entries in r["config_hints"].items():
        print("配置线索",captions.get(k,k),", ".join(str(row["value"]) for row in entries))
    for k in ("precision","tp","max_running","concurrency","no_quantization","no_speculative"):
        if k in g:
            print("本次指定",captions[k],g[k])
    e=r["environment"]
    print("环境",e["os"],"Python",e["python"],"设备节点",e["device_nodes"] or "未知")
    if e["packages"]:
        print("安装包",", ".join(k+" "+v for k,v in e["packages"].items()))
    labels={
        "model_directory_unavailable":"暂未指定可用的模型目录",
        "framework_directory_unavailable":"暂未指定可用的框架目录",
        "no_source_files_read":"未识别到受支持的源码文件",
        "no_architecture_identifier":"模型没有可识别的架构标识",
        "config_unreadable_invalid_or_oversized":"检查模型配置格式、可读性和大小",
        "missing_config":"缺少模型 config.json"
    }
    for note in r["notes"]+r["static"].get("issues",[]):
        print("待核实",labels.get(note,note))
    if e["possible_conflicts"]:
        print("待核实", "设备节点和可见卡设置可能不一致，请检查当前容器与作业分配。")
    advice=r["extensions"]
    for section,label in (("guards","回归风险"),("candidates","候选实验"),("pending","待补证据"),("blocked","受限，跳过"),("revisit","等待新证据")):
        for item in advice.get(section,[])[:8]:
            missing="，缺少 " + "、".join(item["missing"]) if section=="pending" else ""
            print(label, item["id"], item["stage"], item["title"]+missing)
        if len(advice.get(section,[]))>8:
            print("其余条目请查看 --json 输出。")
    for issue in advice.get("issues",[])[:8]:
        print("扩展检查",issue)
    if "header_audit" in r["static"]:
        print("权重文件头",r["static"]["header_audit"])
    raw = r["static"].get("raw_checkpoint", {})
    if raw.get("selection") == "single":
        print("二进制布局线索",raw["format"],raw["storage_layout"],raw["dimensions"])
    if r.get("implementation"):
        for q in r["implementation"]["checks"]:
            print("适配核查",q["signal"],q["prove"])
        for q in r["implementation"]["verify_before_run"]:
            print("运行前",q)
        for kernel in r["implementation"].get("kernels",[])[:4]:
            print("源码候选",kernel["operation"],kernel["path"],"第",kernel["line"],"行",kernel["hypothesis"])
        print("具体文件、行号及验证方法见 --json 下 implementation.sites 和 kernels。")
    for q in r["questions"]:
        print("暂未指定",q["question"])
    print("缺少资料时先做静态诊断。设备节点数量不能证明有空闲卡可用。")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project",default=".")
    ap.add_argument("--config",type=Path,help="optional explicit user JSON file")
    ap.add_argument("--goal",choices=GOALS)
    ap.add_argument("--focus",choices=FOCUS)
    for key in ("model","framework","precision"):
        ap.add_argument("--"+key)
    for key in EXT_FIELDS:
        ap.add_argument("--"+key.replace("_","-"),help="exact identifier for extension matching")
    ap.add_argument("--features",type=lambda raw:[s.strip() for s in raw.replace("，",",").split(",")],
                    help="comma-separated verified feature tags")
    for key in ("tp","max-running"):
        ap.add_argument("--"+key,type=int)
    ap.add_argument("--concurrency",type=number_list)
    for flag in ("--no-quantization","--no-speculative"):
        ap.add_argument(flag,action="store_true",default=None)
    ap.add_argument("--headers",action="store_true",help="read bounded legacy llama2.c .bin headers and selected Safetensors or GGUF headers")
    ap.add_argument("--save-config",type=Path,help="save user selections to a NEW local JSON file")
    ap.add_argument("--ask",action="store_true",help="interactive terminal prompts for missing information")
    ap.add_argument("--json",action="store_true",help="also use JSON in interactive mode")
    test=ap.add_mutually_exclusive_group()
    test.add_argument("--self-test",action="store_true")
    test.add_argument("--demo",action="store_true")
    a=vars(ap.parse_args())
    try:
        if a.pop("self_test") or a.get("demo"):
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                if a.get("demo"):
                    example(root)
                    r=collect(root,{"goal":"optimize"})
                    r.update(synthetic=True,environment="omitted")
                    print(json.dumps(r,ensure_ascii=False,indent=2))
                else:
                    self_test(root)
            return
        a.pop("demo")
        machine=a.pop("json")
        root=directory(Path.cwd(),a.pop("project"))
        config=a.pop("config")
        save=a.pop("save_config")
        ask=a.pop("ask")
        headers=a.pop("headers")
        d=model_info.obj(config,64*1024) if config else {}
        validate(d)
        d.update({k:v for k,v in a.items() if v is not None})
        result=collect(root,d,ask,headers=headers)
        if save:
            if save.suffix.lower() != ".json":
                ap.error("--save-config requires a new .json file")
            chosen={k:v for k,v in result["requested"].items() if v is not None}
            for k,record in result["selected"].items():
                if record["source"]=="explicit":
                    chosen[k]=d[k]
                elif record["source"]=="answer" and not record["path"].startswith("<"):
                    chosen[k]=record["path"]
                elif record["source"]=="answer":
                    print("外部目录未保存，下次请通过命令行传入。",file=sys.stderr)
            os.umask(0o077)
            try:
                with save.open("x",encoding="utf-8") as f:
                    json.dump(chosen,f,ensure_ascii=False,indent=2)
                    f.write("\n")
            except FileExistsError:
                ap.error("该配置文件已存在，未覆盖。请选择新文件名。")
            print("已保存明确选择。自动识别的内容将在下次重新检查。",file=sys.stderr)
        if ask and not machine:
            show(result)
        else:
            print(json.dumps(result,ensure_ascii=False,indent=2))
    except (ValueError, OSError, RecursionError,RuntimeError) as e:
        ap.error(str(e) if type(e) is ValueError else "请检查项目路径和配置文件")

if __name__=="__main__":
    main()
