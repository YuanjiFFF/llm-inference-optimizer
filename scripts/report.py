#!/usr/bin/env python3
"""Render independent experiment reports in one offline HTML file. No external assets."""
import argparse
from html import escape
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from inspect_model import read
from probe import unique_fields


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f2f5f7;color:#182c3c;font:15px/1.6 system-ui,sans-serif;
font-variant-numeric:tabular-nums}main{width:min(1110px,94%);margin:auto;padding:36px 0 80px}
header{padding:30px clamp(18px,4vw,48px);color:white;border-radius:20px;background:#102b3b}
small{font:700 12px monospace;color:#97e7d3;letter-spacing:2px}
h1{margin:8px 0;font-size:clamp(24px,4vw,38px);line-height:1.25}
header p{margin:10px 0 2px;color:#d0e0e8;max-width:82ch}
nav{display:flex;flex-wrap:wrap;gap:8px;margin:20px 0}
a{background:white;border:1px solid #cad7de;color:#215164;padding:6px 13px;border-radius:20px;text-decoration:none}
a:hover,summary:hover{color:#006e5c;background:#ebfbf6}
details{border-radius:16px;border:1px solid #dce3e9;background:white;margin:16px 0;overflow:hidden}
details:target{border-color:#008b78}summary{cursor:pointer;font-size:19px;font-weight:700;padding:18px 22px}
summary span{color:#688393;font:600 15px monospace;margin-right:12px}
em{display:inline-block;font:600 12px system-ui,sans-serif;border-radius:5px;background:#fff0d4;
color:#804609;padding:5px 9px;vertical-align:middle;margin-left:12px}
article{padding:0 22px 22px}article p{color:#4b6373;margin:12px 0 0}
.metrics{display:flex;flex-wrap:wrap;gap:8px}.metrics div{padding:11px 15px;background:#eff5f7;flex:1 1 138px;
border-radius:9px;color:#425b6b;font-size:13px}.metrics b{display:block;color:#153748;font-size:22px}
.scroll{overflow:auto}table{margin-top:16px;border-collapse:collapse;width:100%;white-space:nowrap;text-align:right}
th,td{border-bottom:1px solid #e2e9ec;padding:10px;font-size:14px}th{text-align:right;font-size:12px;color:#466374}
th:first-child,td:first-child{text-align:left;padding-left:0}tr:hover{background:#f3f9fc}
svg{vertical-align:middle;margin-right:8px}.pos{color:#006c59}.neg{color:#a83624}.wait{color:#7f5200}
#compact:checked~details .metrics,#compact:checked~details svg{display:none}
label,input{cursor:pointer}summary:focus-visible,a:focus-visible{outline:3px solid #be842f;outline-offset:-4px}
@media(max-width:600px){article{padding:0 13px 16px}summary{padding:14px;font-size:17px}svg{width:70px}}
@media print{body{background:white}nav,label,input{display:none}main{padding:0;width:100%}
header{color:#152c3c;background:white;padding:0}header p,small{color:#284656}details{break-inside:avoid}
th,td{font-size:9px;padding:4px}svg{width:60px}.scroll{overflow:visible}}
"""


def check(value):
    if not value:
        raise ValueError("report shape")


def num(value, signed=False):
    check(type(value) in (int, float) and math.isfinite(value) and abs(value) < 1e20 and (signed or value >= 0))
    return value


def fmt(value, suffix=""):
    if value is None:
        return "—"
    value = num(value, True)
    digits = f"{value:,.2f}".rstrip("0").rstrip(".") if not 0 < abs(value) < .01 else f"{value:.2g}"
    return digits + suffix


def bar(value, maximum, suffix="", signed=False):
    if value is None:
        return "—"
    num(value, signed)
    center = 70 if signed else 0
    width = abs(value) * (140-center) / (maximum or 1)
    color = "#c84d36" if value < 0 else "#00846f"
    left = center-width if value < 0 else center
    marker = '<path stroke="#617988" d="M70 0v14"/>' if signed else ""
    return (f'<svg width="140" height="14" viewBox="0 0 140 14" aria-hidden="true">'
            f'<rect y="3" width="140" height="8" rx="3" fill="#eaf0f3"/>'
            f'<rect x="{left:.3f}" y="3" width="{width:.3f}" height="8" rx="2" fill="{color}"/>'
            f'{marker}</svg>{fmt(value, suffix)}')


def metrics(*items):
    return '<div class="metrics">' + "".join(f'<div>{escape(k)}<b>{escape(v)}</b></div>' for k,v in items) + '</div>'


def table(columns, rows):
    head = "".join(f"<th scope=col>{escape(v)}</th>" for v in columns)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="scroll" tabindex="0"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def bounded(rows, allow_empty=False):
    check(type(rows) is list and int(not allow_empty) <= len(rows) <= 512 and all(type(r) is dict for r in rows))
    return rows


def trials(data, t):
    history = bounded(data["history"], True)
    count = lambda choice: str(sum(r["decision"] == choice for r in history))
    decisions = dict(keep=("pos", t("保留","Keep")), rollback=("neg", t("回退","Rollback")), retry=("wait", t("复测","Retry")))
    goals = dict(tok_s="token/s", correct_per_s=t("答对/s","Correct/s"), e2e_p95_ms="E2E P95 · ms")
    reasons = dict(every_pair_improved=t("每对均改善","All pairs improved"), mixed_pairs=t("方向不一致","Mixed pairs"),
                   pooled_improvement=t("合并复测后仍改善","Improved across trials"),
                   order_effect=t("交换顺序后不稳定","Order-sensitive"),
                   round_reversal=t("轮次间方向逆转","Direction changed"),
                   severe_loss=t("单对退化过大","Large individual loss"),
                   within_noise=t("未超出波动范围","Within noise"),
                   pooled_loss=t("整体无净收益","No net gain"),
                   aggregate_loss=t("汇总指标退化","Aggregate regression"),
                   limited_pairs=t("小幅改善需补测","Small gain needs more pairs"),
                   quality_or_output_changed=t("质量或输出变化","Output or quality changed"), no_gain=t("无收益","No gain"),
                   request_failure=t("请求失败","Failed request"), state_mismatch=t("状态异常","State mismatch"))
    body = metrics((t("优化目标","Objective"), goals[data["goal"]]), (t("实验 / 预算","Trials / budget"),
                   f'{len(history)} / {fmt(data["budget"])}'), (t("已保留","Kept"), count("keep")),
                   (t("已回退","Rolled back"), count("rollback")))
    scale = max((abs(num(r["gain_pct"], True)) for r in history if r["gain_pct"] is not None), default=0)
    rows, knobs = [], {}
    for r in history:
        css, decision = decisions[r["decision"]]
        check(isinstance(r["changed"], str))
        labels = r["changed"].split("+", 1)
        knob = " + ".join(f"P{knobs.setdefault(name, len(knobs)+1)}" for name in labels)
        reason = " · ".join(reasons.get(v, t("核对约束","Review limits")) for v in r["reasons"][:4])
        stats = r.get("evidence", {})
        check(isinstance(stats, dict))
        wins = f'{fmt(stats["wins"])} / {fmt(stats["pairs"])}' if stats.get("eligible") is True else "—"
        rows.append((fmt(r["trial"]), knob, bar(r["gain_pct"], scale, "%", True),
                     wins, fmt(stats.get("median_pct"), "%"), fmt(stats.get("aggregate_pct"), "%"),
                     fmt(stats.get("noise_pct"), "%"),
                     f'<strong class="{css}">{decision}</strong>', reason))
    if rows:
        body += table([t("序号","Trial"),t("参数","Knob"),t("当轮中位数","Round median"),
                       t("合计胜出 / 对数","Wins / pooled pairs"),t("合并中位数","Pooled median"),
                       t("汇总变化","Aggregate change"),t("波动幅度","Noise margin"),
                       t("决策","Decision"),t("原因","Reason")], rows)
    pending = data["next_trial"] is not None
    body += '<p>' + (t("下一步测量候选。","Measure the candidate next.") if pending else
                      t("仍需独立验收。","Independent validation pending.")) + t(
        " P 编号只在本节有效。正值表示该次目标改善，回退组也保留原读数。",
        " P labels are local to this section. Positive values indicate improvement. Rejected runs remain visible.") + '</p>'
    return t("实验决策","Tuning decisions"), body


def profile(data, t):
    names = dict(compute=t("计算","Compute"), attention=t("注意力","Attention"), communication=t("通信","Communication"),
                 host=t("主机","Host"), memory=t("搬运","Transfers"), unknown=t("待核对","Unresolved"),
                 prefill="Prefill", decode="Decode")
    groups = bounded(data["groups"], True)
    body = metrics((t("优先核查","Investigate"), names[data["bottleneck"]]),
                   (t("选中分组","Selected group"), fmt(data["selected_group"])),
                   (t("主机活动 · µs","Host active · µs"), fmt(data["host_active_us"])))
    rows = []
    for g in groups:
        for row in bounded(g["hotspots"]):
            share = num(row["share_pct"])
            check(share <= 100 and len(rows) < 4096)
            rows.append((fmt(g["group"]), names[row["category"]], bar(share, 100, "%"), fmt(row["exclusive_us"]),
                         fmt(g["active_us"]), fmt(g["overlap_us"]), fmt(row["events"])))
    if rows:
        body += table([t("组","Group"), t("类别","Category"), t("独占占比","Exclusive share"), t("独占 µs","Exclusive µs"),
                       t("组活动 µs","Group active µs"), t("组重叠 µs","Group overlap µs"), t("事件","Events")],rows)
    if data.get("cpu"):
        cpu = data["cpu"]
        check(isinstance(cpu, dict))
        allowed = {"matmul","gemm","gemv","dot","rmsnorm","softmax","attention","copy","collective","rope"}
        for key, field, title in (("operations","operation",t("CPU 算子","CPU operation")),
                                  ("phases","phase",t("CPU 阶段","CPU phase"))):
            detail = []
            for item in bounded(cpu[key], True):
                name = item[field]
                check(name in (allowed if key == "operations" else {"prefill","decode"}))
                share = num(item["share_pct"])
                check(share <= 100)
                detail.append((escape(name), bar(share, 100, "%"), fmt(item["exclusive_us"]), fmt(item["events"])))
            if detail:
                body += table([title, t("主机独占占比","Exclusive host share"),t("独占 µs","Exclusive µs"),
                               t("事件","Events")], detail)
        body += "<p>" + t("算子与阶段分开统计，时间不可相加。",
                          "Operations and phases partition the same timeline. Do not add them.") + "</p>"
    body += '<p>' + t("占比按各组活动时间计算，跨组不可相加。仅供定位，需关闭剖析复测。",
                      "Shares use each group’s active time. Keep groups separate. Retest with profiling off.") + '</p>'
    return t("时间线热点","Trace hotspots"), body


def compare(data, t):
    items = bounded(data["results"])
    body = metrics((t("轮数","Rounds"),fmt(data["rounds"])), (t("并发档位","Load levels"),str(len(items))),
                   (t("待复核档位","Levels to review"),str(sum(bool(r["review"]) for r in items))),
                   (t("输出核验通过档位","Output verified"),str(sum(r["output_verified"] is True for r in items))))
    rows = []
    scale = max(num(r["metrics"][k]["tok_s"]) for r in items for k in ("base","candidate"))
    for r in items:
        for key, label in (("base",t("基线","Baseline")), ("candidate",t("候选","Candidate"))):
            m = r["metrics"][key]
            rows.append((fmt(r["concurrency"]),label,bar(m["tok_s"],scale),fmt(m["e2e_p95"]),fmt(m["client_tpot_p95_ms"]),
                         fmt(m["client_tpot_n"]),fmt(m["answer_rate"])))
    body += table([t("并发","Concurrency"), t("版本","Arm"), "token/s","E2E P95 ms","TPOT P95 ms/token","TPOT n",
                   t("答对/s","Correct/s")], rows)
    body += '<p>' + t("每档只列基线与候选的轮间中位数。请在原报告核对配对变化、输出差异和风险。",
                      "Medians across rounds for base and candidate only. Check paired changes and output drift in the source.") + '</p>'
    return t("固定并发对照","Closed-loop comparison"), body


def service(data, t):
    rounds = bounded(data["rounds"])
    total = sum(num(r["submitted"]) for r in rounds)
    errors = sum(num(r["failed"]) for r in rounds)
    body = metrics((t("请求","Submitted"),fmt(total)), (t("失败","Failures"),fmt(errors)),
                   (t("首段时限 · ms","First budget · ms"),fmt(data["limits"]["first_ms"])),
                   (t("全程时限 · ms","Total budget · ms"),fmt(data["limits"]["total_ms"])))
    rows = []
    for r in rounds:
        check(num(r["success"]) + r["failed"] == r["submitted"] and r["submitted"] > 0)
        rows.append((fmt(r["round"]),bar(r["success"] * 100 / r["submitted"],100,"%"),
                     fmt(r["first_p95_ms"]),fmt(r["total_p95_ms"]),fmt(r["on_time"]),fmt(r["good"]),
                     fmt(r["submitted"]),fmt(r["good_per_s"])))
    body += table([t("轮","Round"),t("成功率","Success rate"), t("首段 P95 ms","First P95 ms"),"E2E P95 ms",
                   t("按时","On time"),t("按时答对","Qualified"),t("提交","Sent"),t("有效回答/s","Qualified/s")], rows)
    body += '<p>' + t("失败计入分母。延迟分位数只含成功请求。按时答对还需完整评分与质量检查。",
                      "Failures stay in the denominator. Latencies cover successes. Qualified answers require grading and quality checks.") + '</p>'
    return t("计划到达服务表现","Scheduled arrivals"), body


def media(data,t):
    s = data["summary"]
    body = metrics((t("请求","Submitted"),fmt(s["submitted"])),(t("失败","Failed"),fmt(s["failed"])),
                   (t("答对/s","Correct/s"),fmt(s["correct_per_s"])), (t("页/s","Pages/s"),fmt(s["pages_per_s"])))
    stages = dict(preprocess=t("预处理","Preprocess"), render=t("页面渲染","Render"), first_visible=t("首段可见","First visible"),
                  service=t("服务调用","Service"),e2e=t("端到端","End-to-end"),all_wall=t("全部请求","All requests"))
    scale = max(num(s[key+"_p95_ms"] or 0) for key in stages)
    body += table([t("阶段","Stage"),"P95 ms","P50 ms",t("样本","Samples")],
                  [(label,bar(s[k+"_p95_ms"],scale),fmt(s[k+"_p50_ms"]),fmt(s[k+"_n"])) for k,label in stages.items()])
    body += '<p>' + t("阶段有包含关系，耗时不能相加。先核对样本数与失败请求。",
                      "Stages can be nested. Check sample counts and failures before interpreting latency.") + '</p>'
    return t("图像与文档","Images and documents"), body


def render(reports, language):
    check(language in ("zh", "en"))
    def t(zh,en):
        return zh if language=="zh" else en
    title = t("推理实验报告","Inference experiments")
    nav, sections = [], []
    for i,data in enumerate(reports, 1):
        check(type(data) is dict and type(data.get("synthetic",False)) is bool)
        matches = [fn for match,fn in (
            (data.get("schema")=="autotune-v1", trials),(data.get("schema")=="profile-trace-v1", profile),
            (data.get("scope")=="closed_loop_comparison_only",compare),(data.get("kind")=="media",media),
            ("schedule_sha" in data and "limits" in data,service)) if match]
        check(len(matches)==1)
        label, body = matches[0](data,t)
        badge = t("导入 · 待核实","Imported · unverified")
        if data.get("synthetic") or data.get("mode")=="synthetic":
            badge = t("合成演示","Synthetic")
        elif data.get("mode")=="dry_run":
            badge = t("本地准备","Dry run")
        nav.append(f'<a href="#r{i}">{i:02} · {escape(label)}</a>')
        sections.append(f'<details open id="r{i}"><summary><span>{i:02}</span>{escape(label)}'
                        f'<em>{escape(badge)}</em></summary><article>{body}</article></details>')
    check(sum(map(len,sections)) < 8*1024*1024)
    note = t("按输入顺序独立展示。各节可能来自不同设备或负载。破折号表示缺少数据。点击标题折叠。",
             "Each input stands alone. Hardware and workloads may differ. A dash means unavailable. Select a title to collapse.")
    compact = t("精简表格","Compact tables")
    return f"""<!doctype html>
<html lang="{language}"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>{STYLE}</style></head>
<body><main><header><small>LLM INFERENCE OPTIMIZER &nbsp; / &nbsp; OFFLINE</small>
<h1>{title}</h1><p>{note}</p></header>
<nav>{''.join(nav)}</nav><input type="checkbox" id="compact"> <label for="compact">{compact}</label>
{''.join(sections)}</main></body></html>"""


def demo():
    import autotune, profile_trace, media_report, service_report, compare as cli
    with TemporaryDirectory() as tmp:
        comparison = cli.evaluate(cli.demo(Path(tmp)))
    arrival = service_report.evaluate([service_report.demo()],service_report.limits(200,900,300))
    return [autotune.demo(),profile_trace.demo(),dict(comparison,synthetic=True),
            dict(arrival,synthetic=True),media_report.demo()]


def invalid(_):
    raise ValueError("invalid JSON")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs",type=Path,nargs="*")
    p.add_argument("--demo",action="store_true")
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--lang",choices=["zh","en"],default="zh")
    p.add_argument("--out",type=Path)
    a = p.parse_args()
    if sum([bool(a.inputs),a.demo,a.self_test])!=1 or len(a.inputs)>16:
        p.error("choose one source, up to 16 input files")
    if a.self_test:
        html = render(demo(),"en")
        assert html.count("<details open")==5 and "<svg" in html and "<script" not in html
        print("PASS · 交互式离线报告与五类演示")
        return 0
    if not a.out or a.out.suffix.lower()!=".html":
        p.error("--out must name a new HTML file")
    try:
        if a.demo:
            result = render(demo(),a.lang)
        else:
            reports, remaining = [], 16*1024*1024
            for path in a.inputs:
                raw = read(path,remaining)
                remaining -= len(raw)
                reports.append(json.loads(raw,object_pairs_hook=unique_fields,parse_constant=invalid))
            result = render(reports,a.lang)
        os.umask(0o077)
        with a.out.open("x",encoding="utf-8") as f:
            f.write(result)
    except (ValueError, TypeError, KeyError, IndexError, OSError, ArithmeticError, RecursionError):
        print("Check input reports, aggregate size and unused output path.",file=sys.stderr)
        return 2
    return 0


if __name__=="__main__":
    sys.exit(main())
