"""Offline index of public accelerator experiments. Matching identifies reading material only."""
import argparse
from datetime import date
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

FILE=Path(__file__).resolve().parents[1]/"assets"/"devices.json"
MODES=("text","vision","vl","ocr","operator")
LEVELS=("raw","report","secondary","support")
FAMILIES={"ascend":"华为昇腾","huawei":"华为昇腾","昇腾":"华为昇腾","mlu":"寒武纪","cambricon":"寒武纪",
          "iluvatar":"天数智芯","dcu":"海光","hygon":"海光","enflame":"燧原","ppu":"平头哥",
          "xpu":"昆仑芯","kunlunxin":"昆仑芯","metax":"沐曦","musa":"摩尔线程","mtt":"摩尔线程",
          "supa":"壁仞","biren":"壁仞","moorethreads":"摩尔线程"}
RELATED={"910b":"华为昇腾","ascend910b":"华为昇腾","br166":"壁仞","br106":"壁仞","c500":"沐曦",
         "昇腾910b":"华为昇腾","华为昇腾910b":"华为昇腾","huawei910b":"华为昇腾",
         "br166c":"壁仞","166c":"壁仞","biren166c":"壁仞","birenbr166c":"壁仞",
         "壁仞166c":"壁仞","壁仞br166c":"壁仞"}

# These are diagnostic hypotheses. A public result cannot establish a supported
# setting on the target, even if the reported device name matches exactly.
STACK = {
    "华为昇腾": "核对 CANN、torch_npu、框架插件、图命中与 HCCL 拓扑，区分图编译与稳态。",
    "摩尔线程": "核对 MUSA、torch_musa、框架插件与实际注意力内核，检查 KV 块长、图命中与 MCCL 拓扑。",
    "壁仞": "核对板卡后缀、SUPA 驱动、运行时及框架插件，查设备算子与主机回退，MoE 另查专家路由。",
    "寒武纪": "核对 MLU 运行时与框架插件，跟踪视觉投影、算子回退和跨设备拷贝。",
    "天数智芯": "核对 CoreX 与实际算子分派，分开登记模拟驱动和实体卡。",
    "海光": "核对 DTK、图捕获范围和长上下文回退，检查真实缓存峰值。",
    "燧原": "核对实际执行设备、运行时与批量，区分生成吞吐和总 token 吞吐。",
    "平头哥": "核对 PPU 运行时、主机查表和跨卡通信，按每卡与整机分别报告。",
    "昆仑芯": "核对 XPU 后端和算子版本，图文另测版面与区域编码。",
    "沐曦": "核对 MACA 与实际设备进程，区分前缀命中与重复提示。",
}

# One variable per trial. Preserve precision and generation semantics.
TRIALS = {
    "unknown": ("baseline", "重复现有配置，分别记录排队、预填充和解码，先确认波动与最慢阶段。"),
    "compute": ("batch_size", "固定请求到达计划，仅换到已支持的相邻计算批量，核对矩阵形状和内核占时。"),
    "communication": ("collective", "在相同多卡布局和消息大小下对照默认与已支持的另一集合通信实现，检查未覆盖的通信时间。"),
    "memory": ("buffer_reuse", "先区分搬运与容量瓶颈。确认重复分配或拷贝后，在相同内存预算下只更换缓冲区复用策略，检查有效状态与峰值。"),
    "prefill": ("prefill_token_budget", "固定请求顺序与并发，只改变预填充 token 预算，检查填充率与解码停顿。"),
    "decode": ("decode_graph", "固定相同解码步数，对照解码图回放和即时执行，预热与捕获成本单列。"),
    "attention": ("attention_backend", "仅切换已支持的同精度注意力实现，验证掩码、缓存有效位置和边界长度。"),
    "host": ("trace_device", "补采设备时间线，区分客户端排队、服务提交与设备等待，再决定是否调整客户端并行度。"),
}
SPECIAL = {
    ("摩尔线程", "attention"): ("kv_block_size", "若当前内核支持多种 KV 块长，固定 FLASH_ATTN 等实际后端及其他开关，只更换一个已支持的块长。查布局回退与跨块续写。"),
    ("摩尔线程", "communication"): ("collective", "固定卡组、进程布局与消息大小，比较已支持的 MCCL 集合通信路径，核验结果、对齐和暴露通信时间。"),
    ("华为昇腾", "communication"): ("collective", "固定 TP、卡间拓扑和消息大小，比较已支持的 HCCL 通信方案。用设备时间线核对未被计算覆盖的间隔。"),
    ("华为昇腾", "decode"): ("decode_graph", "在已支持批量上对照 ACL 图回放与即时执行。分开记录首次捕获、稳态命中和未命中回退，校验换槽后的状态。"),
    ("壁仞", "compute"): ("batch_size", "核实 SUPA 实际矩阵算子后，仅调整相邻批量，比较算子分派。MoE 逐层核对专家 ID 与合并权重。"),
    ("壁仞", "communication"): ("collective", "先区分 TP 归约与专家交换。冻结拓扑和路由，只对占时较大的一种通信切换已支持实现，复查每卡等待。"),
}

def norm(s):
    return re.sub(r"[\s._-]","",s.casefold())

def device_names(record):
    """Accept a known device name with an optional matching vendor prefix."""
    vendor=record["vendor"]
    prefixes={norm(vendor),*(alias for alias,name in FAMILIES.items() if name==vendor)}
    for name in [record["device"],*record["aliases"]]:
        full=norm(name)
        yield full
        for prefix in prefixes:
            yield prefix+full

def records():
    data=json.loads(FILE.read_text(encoding="utf8"))
    names=set()
    for item in data:
        if (set(item)!=set("id vendor device aliases modality evidence workload result limits trial urls checked".split())
            or item["id"] in names or not re.fullmatch(r"[a-z0-9-]+",item["id"])
            or item["modality"] not in MODES or item["evidence"] not in LEVELS
            or any(not isinstance(item[k],str) or not item[k].strip() for k in
                   ("vendor","device","workload","result","limits","trial"))
            or not isinstance(item["aliases"],list) or not all(isinstance(x,str) and norm(x) for x in item["aliases"])
            or not item["urls"] or not isinstance(item["urls"],list)):
            raise ValueError("invalid device evidence")
        date.fromisoformat(item["checked"])
        for url in item["urls"]:
            u=urlsplit(url)
            if u.scheme!="https" or u.username or not u.hostname or u.query:
                raise ValueError("invalid public source")
        names.add(item["id"])
    return data

def lookup(hardware=None,modality=None,evidence=None,identifier=None):
    q=norm(hardware or "")
    data=records()
    scope="all"
    if q:
        exact=[r for r in data if q in device_names(r)]
        if exact:
            scope="device"
            data=exact
        else:
            vendor=FAMILIES.get(q,RELATED.get(q,hardware))
            data=[r for r in data if norm(r["vendor"])==norm(vendor)]
            scope="vendor_only" if data else "unmatched"
    data=[r for r in data if (not modality or r["modality"]==modality)
          and (not evidence or r["evidence"]==evidence) and (not identifier or r["id"]==identifier)]
    return dict(scope=scope,external_only=True,verified_on_target=False,entries=data,
                note="仅作实验设计线索。vendor_only 仅同厂商。support 没有性能记录。不得据此排名或覆盖用户精度与推测解码约束。")

def brief(hardware):
    if not hardware:
        return None
    r=lookup(hardware)
    vendors={d["vendor"] for d in r["entries"]}
    r["vendor_hint"]=next(iter(vendors)) if len(vendors)==1 else None
    r["entries"]=[{k:d[k] for k in ("id","device","modality","evidence")} for d in r["entries"]]
    return r

def plan(result, hardware, bottleneck="unknown", tp=None):
    """Give an agent one bounded test to consider, never a launch command."""
    matched = lookup(hardware)
    vendor = next(iter({r["vendor"] for r in matched["entries"]}), None)
    scope = matched["scope"]
    checks = ["确认权限、隔离资源与回退配置。固定构建、精度、题序、输出策略和缓存冷热。"]
    if scope == "vendor_only":
        checks.append("只有同厂线索，逐项确认本机型号、插件能力和可用参数，不能照搬其他型号的数值。")
    if vendor:
        checks.append(STACK.get(vendor, "核对设备实际执行路径和后端构建。"))
    if not vendor:
        variable, trial = "identify_device", "先核实完整设备型号与当前运行时，暂不选择厂商优化。"
    elif bottleneck == "communication" and (tp is None or tp == 1):
        variable, trial = "trace_communication", "先核实通信域与参与卡数。单路 TP 仍可能有专家交换或主机搬运，暂不切换跨卡实现。"
    else:
        variable, trial = SPECIAL.get((vendor, bottleneck), TRIALS[bottleneck])
    return dict(external_only=True, verified_on_target=False, scope=scope, vendor=vendor,
                bottleneck=bottleneck, tp=tp, checks=checks, variable=variable, experiment=trial,
                metrics=["correct", "failures", "tok_s", "correct_per_s", "first_p95_ms", "e2e_p95_ms", "peak_mib"],
                rollback="新增错误、有效状态差异、OOM 或违反用户时限时恢复原配置并复核。若收益被波动覆盖，保留基线。",
                reference_ids=[r["id"] for r in result["entries"]],
                exact_benchmark_ids=[r["id"] for r in result["entries"] if scope=="device"
                                     and r["evidence"] in ("raw","report")])

def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--hardware",help="model or family, e.g. 910B3, S4000, MLU or 海光")
    p.add_argument("--modality",choices=MODES)
    p.add_argument("--evidence",choices=LEVELS)
    p.add_argument("--id")
    p.add_argument("--summary",action="store_true")
    p.add_argument("--plan",action="store_true",help="suggest one offline diagnostic trial for --hardware")
    source=p.add_mutually_exclusive_group()
    source.add_argument("--bottleneck",choices=tuple(TRIALS))
    source.add_argument("--profile",type=Path,help="measured profile-trace JSON, same build and load")
    p.add_argument("--tp",type=int,help="tensor parallel degree, for --plan")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        assert len(records())>=10 and lookup("ascend_910b3")["scope"]=="device"
        assert lookup("910b")["scope"]=="vendor_only" and not lookup("BR166","vl")["entries"]
        assert lookup("P800","ocr")["entries"][0]["evidence"]=="support" and not lookup("undefined")["entries"]
        assert lookup("mlu370_x8","vl")["entries"] and not lookup("S4000","vl")["entries"]
        for name in ("摩尔线程 S4000","Moore Threads S4000","MTT-S4000"):
            assert lookup(name)==lookup("S4000")
        for name in ("BR166C","壁仞 166C","Biren BR-166C"):
            hit=lookup(name)
            assert hit["scope"]=="vendor_only" and not hit["verified_on_target"]
            assert all(r["vendor"]=="壁仞" for r in hit["entries"])
        assert lookup("Biren S4000")["scope"]=="unmatched"
        assert plan(lookup("S4000"),"S4000","attention")["variable"]=="kv_block_size"
        assert not plan(lookup("BR166C"),"BR166C","compute")["exact_benchmark_ids"]
        assert not plan(lookup("BR166"),"BR166")["exact_benchmark_ids"]
        assert plan(lookup("910B3"),"910B3","communication",1)["variable"]=="trace_communication"
        print(json.dumps(dict(self_test="pass",evidence_records=len(records()))))
        return
    if a.plan and not norm(a.hardware or ""):
        p.error("--plan requires --hardware")
    if not a.plan and (a.bottleneck or a.profile or a.tp is not None):
        p.error("--bottleneck, --profile and --tp require --plan")
    if a.tp is not None and a.tp < 1:
        p.error("--tp must be positive")
    result=lookup(a.hardware,a.modality,a.evidence,a.id)
    if a.plan:
        hint=None
        if a.profile:
            import autotune
            try:
                hint=autotune.profile_hint(autotune.load(a.profile))
                a.bottleneck=hint["focus"]
            except (ValueError, KeyError, TypeError, OSError, RecursionError):
                p.error("expected a local measured profile-trace JSON report")
        result["plan"]=plan(result, a.hardware, a.bottleneck or "unknown", a.tp)
        if hint:
            result["plan"]["profile_sha256"]=hint["source"]
    if a.summary:
        result["entries"]=[{k:d[k] for k in ("id","vendor","device","modality","evidence")} for d in result["entries"]]
    print(json.dumps(result,indent=2,ensure_ascii=False))

if __name__=="__main__":
    main()
