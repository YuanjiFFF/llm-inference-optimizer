#!/usr/bin/env python3
"""Bounded, static source clues for an unfamiliar engine. No project imports.

scan(root: Path, model_type=None, text_model_type=None) -> dict for an approved framework directory.
model_sites is a ranked list of model-specific declaration hints, if requested.
roles maps each role to status (candidate/ambiguous/not_found), candidates
(relative path, 1-based line, kind), hit_lines, truncated, and next_evidence.
coverage reports visited entries, read files, byte counts and skipped reasons.
A hit cannot prove reachability. No snippets or absolute paths are returned.
"""
import argparse
from collections import Counter, deque
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import stat
import sys
from tempfile import TemporaryDirectory

LIMITS = dict(entries=12000, files=2500, bytes=16 << 20, file_bytes=512 << 10,
              depth=12, line_bytes=8192, per_role=5)
SOURCE = {".py", ".cc", ".cpp", ".c", ".h", ".hpp", ".cxx", ".cu", ".cuh", ".rs",
          ".go", ".hip", ".mlu", ".metal", ".m", ".mm", ".swift", ".zig", ".ts", ".js"}
SKIP = {"tests", "test", "examples", "benchmarks", "fixtures", "docs", "venv", "node_modules",
        "vendor", "third_party", "build", "dist", "site-packages", "__pycache__", "target"}
PRIVATE = re.compile(r"(?i)(?:sk-|gh[pousr]_|github_pat_|hf_|AKIA)[\w-]{10,}|"
                     r"password|credential|api[_-]?key|secret|private[_-]?key|(?:^|[_.-])token[_.-]?\d{8}")
MARKER = b"# inference-agent-cli: built-in diagnostics"

# Match identifiers, not string literals, and normalize snake_case and camelCase.
ROLES = {
    "registration": ("modelregistry registermodel modelmapping modelarchitectures "
                     "registerarchitecture createmodel buildmodel automodelforcausallm "
                     "resolvemodel modelrunnerfactory modelfactory modeltype",
                     "沿启动入口核对真实架构名、注册结果与选中的类，测试不支持的配置。"),
    "loading": ("loadweights weightloader loadcheckpoint loadmodel loadstatedict frompretrained "
                "loadtensor weightsiterator safetensorsweightsiterator modelloader llamamodelloadfromfile "
                "readcheckpoint memorymapweights mmapweights loadmodelweights readweights",
                "核对检查点每项去向、共享权重及漏载或多载项，在真实权重上复核。"),
    "sharding": ("tensorparallel tensorparallelsize shardweights shardtensor splitweights partitionweights "
                 "columnparallellinear rowparallellinear qkvparallellinear vocabparallelembedding "
                 "gettensorparallelrank tpworldsize tprank",
                 "用可识别的张量逐卡验证切片与回拼，重点核对 Q/K/V 头和门控配对。"),
    "forward": ("forward forwardpass executemodel modelrunner runmodel forwarddecode forwardprefill "
                "forwardextend forwardbatch forwardbatchasync decode prefill llamadecode llamaencode",
                "给定固定输入与参考前缀，比较首步和多步的首个数值分叉，分开预填充与解码。"),
    "attention": ("attention selfattention flashattention pagedattention flashattn flashattnfunc "
                  "scaleddotproductattention attentionbackend npu_fusion_attention npu_fused_infer_attention_score "
                  "linearattention gateddeltanet chunkgateddeltarule",
                  "核对层序、位置、掩码和真实后端，分别验证快路径及边界形状的回退。"),
    "state": ("kvcache pastkeyvalues pastkeyvalue convstate convstates recurrentstate recurrentstates "
              "blocktable blocktables slotmapping slotmap cacheengine cachemanager kvpool "
              "requesttotokenpool resetcache keycache valuecache cachek cachev "
              "cachedselfkeys cachedselfvalues cachedselfattnkeys cachedselfattnvalues",
              "逐请求核对有效缓存和递归状态，复现换序、取消、缩批、填充与槽位重用。"),
    "scheduler": ("scheduler schedule schedulebatch runningbatch waitingqueue addrequest "
                  "continuousbatching nextbatch batchmanager prepareschedule generatebatchasync",
                  "还原一条请求的入队、合批、抢占和释放，核对发出并发与实际活跃批量。"),
    "collectives": ("allreduce allgather allgatherintotensor reducescatter reducescattertensor "
                    "alltoall alltoallsingle tensor_model_parallel_all_reduce "
                    "hcclallreduce ncclallreduce hcclallgather ncclallgather hcclreducescatter "
                    "ncclreducescatter",
                    "核对通信组和归约顺序，在各卡时间线上定位真正阻塞下游的等待。"),
    "graph": ("cudagraph npugraph aclgraph aclmdlriexecuteasync graphreplay capturegraph "
              "replaygraph capturebegin captureend graphcapture cudagraphlaunch",
              "核对实际图命中、输入形状、地址复用与失配回退，预热后比较无采集的真实耗时。"),
    "backend": ("selectbackend getbackend getattnbackend attentionbackend registerbackend "
                "torch_npu aclrtsetdevice aclinit ascendc aclnn cuda_launch_kernel "
                "triton registerkernel torch_library_impl devicebackend dispatchkernel ggmlbackendgraphcompute "
                "onnxruntime inferencesession ortcreatesession ortsession cpuexecutionprovider "
                "cblas_sgemv cblas_sgemm _mm512_mul_ps _mm256_mul_ps",
                "由调用处追到实际设备分派，核实插件版本、算子支持的精度与回退条件。"),
    "serving": ("chatcompletions createchatcompletion createcompletion completions handlecompletion "
                "servemodel startserver addapiroute fastapi uvicorn httphandler streamgenerate "
                "apiserver requesthandler",
                "用相同输入对照直调与服务，核对模板、停止规则、首个有效片段和返回用量。"),
}
ALIASES = {}
for _role, (_words, _) in ROLES.items():
    for _word in _words.split():
        ALIASES.setdefault(_word.replace("_", "").lower(), []).append(_role)
SUFFIXES = ("attention", "scheduler", "kvcache", "modelregistry", "modelloader", "graphreplay")
WORD = re.compile(rb"[a-zA-Z_][a-zA-Z0-9_]*")
DECL = re.compile(rb"(?:\b(?:class|struct|fn|func|def|trait|function|interface|enum|type)\s+"
                  rb"(?:\([^)]{1,100}\)\s+)?|::)\s*$")
NATIVE = re.compile(rb"^(?:static\s+|inline\s+|virtual\s+|extern\s+|const\s+)*"
                    rb"(?:void|bool|int|float|auto|Status|Tensor|Result)(?:\s+[*& ]*|[*&][*& ]*)$")
PY_MARK = re.compile(rb'''\'\'\'|"""|#|'|"''')
OTHER_MARK = re.compile(rb'''//|/\*|'|"|\x60''')
KINDS = ("declaration_hint", "call_or_signature", "assignment", "reference")
SESSION_CREATE = re.compile(rb"\b([a-zA-Z_][\w]{0,60})\s*=\s*(?:\w+\.)?InferenceSession\s*\(")
SESSION_RUN = re.compile(rb"\b([a-zA-Z_][\w]{0,60})\.run(?:_with_iobinding)?\s*\(")
NUMBER = rb"([0-9]{1,16}(?:\.[0-9]{0,15})?(?:[eE][+-]?[0-9]{1,3})?)[fF]?"
THETA = re.compile(rb"\b(?:rope_theta|rotary_base|rope_freq_base)\s*=\s*" + NUMBER +
                   rb"(?=\s*(?:$|[,;)}]))", re.I)
INV_FREQ = re.compile(rb"\b(?:inv_?freq|freq|frequency)\s*=\s*1(?:\.0*)?f?\s*/\s*"
                      rb"(?:std::)?powf?\(\s*" + NUMBER +
                      rb"\s*,[^;\n]{0,100}\b(?:head_dim|head_size|rotary_dim|headDim)\b", re.I)
NONMODEL_DECODE = re.compile(rb"\b(?:tokenizer\w*|detokenizer\w*|bpe|utf8|vocab\w*)\b", re.I)
MODEL_DECL = re.compile(rb"^\s*(?:(?:pub|public|private|export|final|abstract)\s+)*"
                        rb"(?:class|struct|type)\s+([A-Za-z_]\w{0,159})\b")
REGISTER = re.compile(rb"^\s*@(?:\w+\.)*register_?(?:model_?)?loader\b", re.I)
MODEL_KINDS = ("registered_loader", "loader_declaration", "model_declaration", "config_declaration")


def model_rank(line, family, registered):
    decl=MODEL_DECL.match(line)
    if not decl:
        return None
    name=decl.group(1).lower().replace(b"_",b"")
    if not name.startswith(family):
        return None
    rest=name[len(family):]
    if rest in (b"loader",b"modelloader",b"weightsloader",b"converter"):
        return 0 if registered else 1
    if rest in (b"",b"model",b"forcausallm",b"lmheadmodel",b"forconditionalgeneration",
                b"forseq2seqlm",b"decoder",b"transformer",b"textmodel"):
        return 2
    if rest in (b"config",b"textconfig",b"configuration"):
        return 3
    return None


def visible(line, marker, closing):
    """Suppress common strings and comments. Do not attempt to parse any language."""
    parts, pos = [], 0
    while pos < len(line):
        if closing:
            i = line.find(closing, pos)
            if i < 0:
                break
            pos = i + len(closing)
            if closing != b"*/" and i > 0 and line[i-1:i] == b"\\":
                continue
            closing = b""
            continue
        found = marker.search(line, pos)
        if not found:
            parts.append(line[pos:])
            break
        parts.append(line[pos:found.start()])
        token, pos = found.group(), found.end()
        if token in (b"#", b"//"):
            break
        closing = b"*/" if token == b"/*" else token
    return b" ".join(parts), closing if len(closing) > 1 or closing == b"\x60" else b""


def clues(data, suffix, skipped, theta=None, families=None, matches=None):
    marker = PY_MARK if suffix == ".py" else OTHER_MARK
    closing = b""
    sessions=set()
    registered=False
    for number, line in enumerate(data.split(b"\n"), 1):
        if len(line) > LIMITS["line_bytes"]:
            skipped["long_lines"] += 1
            registered=False
            continue
        if not closing and not line.strip():
            continue
        if closing or marker.search(line):
            line, closing = visible(line, marker, closing)
        if families and matches is not None and line.strip():
            hits = {}
            for source, family in families.items():
                rank=model_rank(line,family,registered)
                if rank is not None:
                    hits[source]=rank
            if hits:
                matches.append((min(hits.values()), number, tuple(hits)))
                matches.sort()
                del matches[LIMITS["per_role"]:]
            registered=bool(REGISTER.match(line))
        if theta is not None and len(theta)<LIMITS["per_role"]:
            m = THETA.search(line) or INV_FREQ.search(line)
            if m and 0 < (value := float(m.group(1))) <= 2**48:
                theta.append(dict(line=number,value=value,
                                  kind="assigned" if m.re is THETA else "inverse_frequency"))
        row = {}
        if suffix==".py":
            session=SESSION_CREATE.search(line)
            if session and len(sessions)<16:
                sessions.add(session.group(1))
                row["loading"]=1
            if any(m.group(1) in sessions for m in SESSION_RUN.finditer(line)):
                row["forward"]=1
        for token in WORD.finditer(line):
            if token.end() - token.start() > 120:
                continue
            key = token.group().decode("ascii").lower().replace("_", "")
            roles = ALIASES.get(key)
            if not roles:
                if key.startswith("aclnn"):
                    roles = ("backend",)
                elif key.endswith(SUFFIXES):
                    roles = ALIASES[next(x for x in SUFFIXES if key.endswith(x))]
                else:
                    continue
            left = line[max(0,token.start()-150):token.start()].lstrip()
            right = line[token.end():token.end()+30].lstrip()
            if key=="decode" and (NONMODEL_DECODE.search(line) or
                                  (suffix != ".py" and not DECL.search(left)
                                   and not NATIVE.fullmatch(left) and
                                   not re.search(rb"(?i)\b(?:model|transformer|runner|engine|logits)\b",line))):
                continue
            if key in ("keycache","valuecache","cachek","cachev"):
                # Prefer state reads/writes over allocation and field declarations.
                rank = 2 if b"=" in left or right.startswith(b"[") else 3
            elif DECL.search(left) or (suffix != ".py" and NATIVE.fullmatch(left)):
                rank = 0
            elif key == "decode" and suffix == ".py":
                # Bytes.decode() and tokenizer.decode() are not model forward passes.
                continue
            elif right.startswith(b"("):
                rank = 1
            elif right.startswith(b"=") and not right.startswith(b"=="):
                rank = 2
            else:
                rank = 3
            for role in roles:
                row[role] = min(row.get(role, rank), rank)
        for role, rank in row.items():
            yield role, rank, number


def linked(info):
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) &
                                              getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def authorized(project, framework=Path(".")):
    p, f = Path(project), Path(framework)
    if f.anchor or ".." in f.parts or ".." in p.parts:
        raise ValueError("目标框架须为项目内的相对目录")
    p = p.absolute()
    if p in (Path(p.anchor), Path.home().absolute()):
        raise ValueError("请指定具体项目目录")
    for path in (p, *(p.joinpath(*f.parts[:i]) for i in range(1,len(f.parts)+1))):
        info = path.lstat()
        if linked(info) or not stat.S_ISDIR(info.st_mode):
            raise ValueError("请指定可读且不含链接的目录")
    return (p/f).resolve(strict=True)


@contextmanager
def directory(base, rel):
    """Pin each directory to its descriptor when the host supports openat."""
    if (os.open in os.supports_dir_fd and os.scandir in os.supports_fd
            and hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY")):
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        fd = os.open(base, flags)
        try:
            for part in rel.parts:
                new = os.open(part, flags, dir_fd=fd)
                os.close(fd)
                fd = new
            yield fd
        finally:
            os.close(fd)
    else:
        yield authorized(base, rel)


def read(parent, name, left):
    limit = min(LIMITS["file_bytes"], left)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    if isinstance(parent, int):
        fd = os.open(name, flags, dir_fd=parent)
    else:
        if linked((parent/name).lstat()):
            raise ValueError("link")
        fd = os.open(parent/name, flags | getattr(os, "O_BINARY", 0))
    with os.fdopen(fd, "rb") as f:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError("size_or_type")
        data = f.read(limit + 1)
        if len(data) > limit:
            raise ValueError("size")
        return data


def scan(root: Path, model_type=None, text_model_type=None) -> dict:
    base = authorized(root)
    families={}
    for source, value in (("config", model_type), ("text_config", text_model_type)):
        if isinstance(value,str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}",value):
            families[source]=re.sub(r"[._-]","",value.lower()).encode("ascii")
    model_sites=[]
    queue = deque([Path(".")])
    counts, skipped, languages = Counter(), Counter(), Counter()
    top = {role:[] for role in ROLES}
    rope_constants = []
    total = entries = files = 0
    exhausted = False
    while queue and not exhausted:
        rel = queue.popleft()
        try:
            with directory(base, rel) as parent:
                children = []
                with os.scandir(parent) as it:
                    for e in it:
                        if entries >= LIMITS["entries"]:
                            exhausted = True
                            skipped["entry_limit"] += 1
                            break
                        entries += 1
                        if (e.name.lower() in SKIP or PRIVATE.search(e.name)
                                or not re.fullmatch(r"[\w][\w.+-]{0,99}",e.name)):
                            skipped["excluded_name"] += 1
                            continue
                        try:
                            info = e.stat(follow_symlinks=False)
                        except OSError:
                            skipped["unreadable"] += 1
                            continue
                        if linked(info):
                            skipped["link"] += 1
                        else:
                            children.append((e.name, info.st_mode, info.st_size))
                for name, mode, size in sorted(children):
                    child = rel / name
                    if stat.S_ISDIR(mode):
                        if len(child.parts) > LIMITS["depth"]:
                            skipped["depth"] += 1
                        else:
                            queue.append(child)
                        continue
                    suffix = child.suffix.lower()
                    if not stat.S_ISREG(mode) or suffix not in SOURCE:
                        skipped["unsupported"] += 1
                        continue
                    if size > LIMITS["file_bytes"]:
                        skipped["oversized"] += 1
                        continue
                    if files >= LIMITS["files"] or size > LIMITS["bytes"] - total:
                        exhausted = True
                        skipped["file_or_byte_limit"] += 1
                        break
                    try:
                        data = read(parent, name, LIMITS["bytes"] - total)
                    except (ValueError, OSError):
                        skipped["unreadable"] += 1
                        continue
                    files += 1
                    total += len(data)
                    if b"\0" in data or MARKER in data[:140].splitlines():
                        skipped["binary_or_helper"] += 1
                        continue
                    languages[suffix] += 1
                    path = child.as_posix()
                    constants, matches=[], []
                    for role, rank, number in clues(data, suffix, skipped, constants, families, matches):
                        counts[role] += 1
                        group = top[role]
                        item = (rank,path,number)
                        if len(group) < LIMITS["per_role"] or item < group[-1]:
                            group.append(item)
                            group.sort()
                            del group[LIMITS["per_role"]:]
                    if matches:
                        model_sites.extend((r,path,n,sources) for r,n,sources in matches)
                        model_sites.sort()
                        del model_sites[LIMITS["per_role"]:]
                    for hint in constants:
                        if len(rope_constants)<16:
                            rope_constants.append(dict(path=path,**hint))
        except OSError:
            skipped["unreadable_directory"] += 1
    roles = {}
    for role, candidates in top.items():
        roles[role] = {
            "status": "ambiguous" if counts[role] > 1 else "candidate" if candidates else "not_found",
            "hit_lines": counts[role], "truncated": counts[role] > len(candidates),
            "candidates": [dict(path=p,line=n,kind=KINDS[r]) for r,p,n in candidates],
            "next_evidence": ROLES[role][1],
        }
    coverage = dict(entries=entries,files_read=files,files_scanned=sum(languages.values()),
                    bytes_read=total,by_extension=dict(languages),skipped=dict(skipped),
                    budget_exhausted=exhausted,limits=dict(LIMITS))
    return dict(evidence="static_hints_only",runtime_verified=False,roles=roles,coverage=coverage,
                rope_constants=rope_constants,
                model_sites=[dict(path=p,line=n,kind=MODEL_KINDS[r],matched_configs=list(sources))
                             for r,p,n,sources in model_sites],
                limitations=["候选行以框架根目录为起点，按声明、调用、赋值、引用线索排序，未验证实际可达性。",
                             "静态词法可能漏掉动态注册、宏、别名和跨行表达式，也可能误判注释或字符串。",
                             "多处命中要从启动入口核实调用链。跳过项、预算和未命中项都不能证明缺少实现。"])


def self_test():
    with TemporaryDirectory() as tmp:
        project = Path(tmp)
        root = project / "river"
        root.mkdir()
        (root / "main.py").write_text('raise RuntimeError("NEVER_RAN")\n# all_reduce()\n'
                    '"""doc\\n\nregister_model()\n"""\n@register_model\n'
                    'b"some".decode("utf8")\nclass LuminaAttention:\n    def forward(self, kv_cache): pass\n'
                    'def load_weights(self): pass\nclass Scheduler: pass\napi = FastAPI()\n'
                    'key = "sk-NEVERPRINT1234"\n',encoding="utf-8")
        (root / "native.cpp").write_text('/* forward(); */\nvoid Engine::Forward() {\n'
                    'HcclAllReduce(...);\naclnnMatmul(...);\n}\n',encoding="utf-8")
        (root / "dist.rs").write_text('fn shard_weights() {}\n',encoding="utf-8")
        (root / "bridge.go").write_text('func (a *Runner) CaptureGraph() {}\n',encoding="utf-8")
        (root / "api_key.py").write_text("def forward(): pass")
        (root / "bundle.py").write_bytes(MARKER+b"\ndef forward(): pass")
        (root / "huge.py").write_bytes(b"#" * (LIMITS["file_bytes"]+1))
        if os.name == "posix":
            (project / "outside.py").write_text("class Scheduler: pass")
            (root / "link.py").symlink_to(project / "outside.py")
            (root / "linked").symlink_to(project, target_is_directory=True)
            try:
                authorized(project,Path("river/linked"))
            except ValueError:
                pass
            else:
                raise ValueError("不应跟随链接")
        result = scan(authorized(project, Path("river")))
        roles = result["roles"]
        assert all(r["candidates"] for r in roles.values())
        assert roles["forward"]["status"] == "ambiguous" and roles["forward"]["hit_lines"] == 2
        assert roles["registration"]["hit_lines"] == 1 and roles["registration"]["candidates"][0]["line"] == 6
        assert roles["collectives"]["hit_lines"] == 1
        assert not any(s in json.dumps(result) for s in ("NEVER",str(project),"api_key.py","link.py"))
        assert result["coverage"]["files_scanned"] == 4
        if os.name == "posix":
            assert result["coverage"]["skipped"]["link"] == 2
        (root / "other.py").write_text("def forward(): pass\n"*10)
        assert scan(root)["roles"]["forward"]["truncated"]
        assert roles["serving"]["status"] == "candidate"
        assert result["coverage"]["skipped"]["oversized"] == 1
        try:
            authorized(project, Path("../outside"))
        except ValueError:
            pass
        else:
            raise ValueError("不能跳出工作区")
        (root / "main.py").unlink()
        assert scan(root)["roles"]["registration"]["status"] == "not_found"
        assert not scan(project/"river")["coverage"]["budget_exhausted"]
        single=project/"single"
        single.mkdir()
        (single/"infer.c").write_text(
            "char* decode(Tokenizer* t,int id); char* s=decode(tokenizer,id);\n"
            "float* forward(int id){ s->k = s->key_cache + pos; s->v = s->value_cache + pos; }\n"
            "void read_checkpoint() {memory_map_weights();}\n"
            "float freq=1.0f / powf(10000.0f,head_dim / head_size);\n"
            "float x=pow(321,4); // rope_theta=54321\n"
            "/* rope_theta=888 */\n")
        one=scan(single)
        assert one["roles"]["forward"]["hit_lines"]==1
        assert one["roles"]["forward"]["candidates"][0]["kind"]=="declaration_hint"
        assert one["roles"]["state"]["hit_lines"]==1 and one["roles"]["loading"]["hit_lines"]==1
        assert one["rope_constants"]==[dict(path="infer.c",line=4,value=10000.,kind="inverse_frequency")]
        (single/"runtime.py").write_text("import onnxruntime as ort\ns=ort.InferenceSession(path)\n"
                                         "rope_theta=1e5\nx='rope_theta=42'\nrope_theta=1000*2\n"
                                         "other.run()\nresult=s.run(None, inputs)\n")
        two=scan(single)
        assert two["roles"]["backend"]["hit_lines"]==2
        assert two["roles"]["forward"]["hit_lines"]==2
        assert [k["value"] for k in two["rope_constants"]]==[10000,100000]
        (single/"batch.cc").write_text("pool->forward_batch_async(ids);\n"
                "pool->generate_batch_async(ids);\n*cached_self_keys = std::move(keys);\n"
                "cached_self_attn_values = &state.at(i);\n")
        roles=scan(single)["roles"]
        assert roles["forward"]["hit_lines"]==3 and roles["scheduler"]["hit_lines"]==1
        assert any(c["path"]=="batch.cc" for c in roles["state"]["candidates"])
        (single/"models.py").write_text(
            "class River2Config: pass\nclass River2ForCausalLM: pass\n"
            "class River20Loader: pass\nclass River2Loader: pass\n"
            "@register_loader('River2Config')\nclass River2ModelLoader: pass\n"
            "# class River2Loader: pass\n'''class River2Loader: pass'''\n")
        hits=scan(single,model_type="river_2")["model_sites"]
        assert hits[0]==dict(line=6,path="models.py",kind="registered_loader",matched_configs=["config"])
        assert [h["line"] for h in hits]==[6,4,2,1]
        assert not scan(single)["model_sites"] and not scan(single,".*")["model_sites"]
        (single/"models.py").write_text(
            "class Tide3Loader: pass\nclass Tide3ForCausalLM: pass\n"
            "class Tide3ForConditionalGeneration: pass\nclass Tide3TextModel: pass\n"
            "class Tide3TextLoader: pass\nclass Tide30Loader: pass\n")
        both=scan(single,model_type="tide_3",text_model_type="tide_3_text")
        hits=both["model_sites"]
        assert [h["line"] for h in hits]==[1,5,2,3,4]
        assert [h["matched_configs"] for h in hits]==[
            ["config"], ["text_config"], ["config"], ["config"], ["config","text_config"]]
        assert scan(single,"tide_3",".*")["model_sites"]==scan(single,"tide_3")["model_sites"]
        assert [h["line"] for h in scan(single,None,"tide_3_text")["model_sites"]]==[5,4]
    return dict(self_test="pass",synthetic=True,roles=len(ROLES))


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, '{"error":"invalid_arguments"}\n')


def main():
    p = Parser(description=__doc__, prog="engine_map",allow_abbrev=False)
    p.add_argument("--project",type=Path,default=Path("."))
    p.add_argument("--framework",type=Path,default=Path("."))
    p.add_argument("--model-type",help="Optional explicit model_type to locate model-specific declarations")
    p.add_argument("--text-model-type",help="Also match the nested text_config.model_type in the same scan")
    p.add_argument("--self-test",action="store_true")
    args = p.parse_args()
    try:
        result = self_test() if args.self_test else scan(authorized(args.project,args.framework),
                                                        args.model_type,args.text_model_type)
    except (OSError, ValueError, RuntimeError, AssertionError):
        print(json.dumps({"error":"self_test_failed" if args.self_test else "unavailable_or_unsafe_directory"}))
        return 1
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if args.self_test or result["coverage"]["files_scanned"] else 1


if __name__ == "__main__":
    sys.exit(main())
