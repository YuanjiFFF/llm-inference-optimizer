#!/usr/bin/env python3
"""Audit one fixed-arrival, natural-response workload. Uses no model or network."""
import argparse
from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path
import re

if __package__:
    from .probe import unique_fields, sha, percentile, token_latencies
    from . import split_eval
else:
    from probe import unique_fields, sha, percentile, token_latencies
    import split_eval

NATURAL = dict(temperature=0, n=1, ignore_eos=False, add_special_tokens=False, stream=True)


def invalid_constant(_):
    raise ValueError("JSON 中不能有非有限数")


def require(test, why):
    if not test:
        raise ValueError(why)


def number(v):
    return type(v) in (float, int) and math.isfinite(v) and v >= 0


def positive(v):
    return type(v) is int and v > 0


def digest(v):
    return isinstance(v, str) and bool(re.fullmatch("[a-f0-9]{64}", v))


def limits(first=None, total=None, gap=None, minimum=None, errors=None, cost=None):
    for v in (first, total, gap):
        require(v is None or (number(v) and v>0), "延迟预算须为正数，单位毫秒")
    for v in (minimum, errors):
        require(v is None or (number(v) and v<=100), "比例须为 0 到 100")
    require(cost is None or number(cost), "每小时成本须为非负数")
    require(minimum is None or (first is not None and total is not None),
            "指定按时答对比例时，需要同时设置首段和完整响应期限")
    return dict(first_ms=first,total_ms=total,gap_ms=gap,min_good_pct=minimum,
                max_failure_pct=errors,hourly_cost=cost)


def assess(run, cap):
    rows, client = run["requests"], run["client"]
    require(run["mode"]=="natural" and client["load"]=="scheduled-arrival-v1",
            "仅支持 arrival.py 的自然结束记录，闭环对照请使用 compare.py")
    require(positive(run["concurrency"]) and positive(run["planned_count"])
            and isinstance(rows,list) and len(rows)==run["planned_count"], "请求缺失或负载上限不明")
    require(all(positive(run[k]) for k in ("round","planned_rounds","start_round")), "轮次元数据缺失")
    require(digest(client["model_sha"]) and isinstance(client["build"],str) and
            client["build"].strip() and client["scoring"],"缺少模型、构建或评分信息")
    expected_generation = dict(NATURAL)
    if "return_token_ids" in client["generation"]:
        expected_generation["return_token_ids"] = True
    require(positive(client.get("timeout_s")) and client["scoring"] in ("none","exact-strip-v1")
            and split_eval.canonical(client["generation"])==split_eval.canonical(expected_generation),
            "不是预期的自然回答配置或评分方式")
    if client["scoring"]!="none":
        require(digest(client["labels_sha"]), "缺少评分依据摘要")
    else:
        require(client.get("labels_sha") is None,"未启用精确评分却有标签摘要")
    events, schedule, keys, waits, firsts, totals, gaps = [],[],[],[],[],[],[]
    counts, failures = Counter(), Counter()
    output_tokens = 0
    dispatch, queue = [], []
    models = set()
    ids = set()
    rps = client["rps"]
    require(rps is None or (number(rps) and rps>0), "无效到达速率")
    timed = cap["first_ms"] is not None and cap["total_ms"] is not None
    latency_budget = cap["first_ms"] is not None or cap["total_ms"] is not None
    for i,x in enumerate(rows):
        uid = x["id"]
        require(isinstance(uid,str) and uid.strip() and uid not in ids and digest(x["input_sha"])
                and positive(x["input_tokens"]) and positive(x["target"]), "题目身份、长度或上限无效")
        ids.add(uid)
        keys.append([uid,x["input_sha"],x["input_tokens"],x["target"]])
        scheduled, start, end = (x[k] for k in ("scheduled_ms","start_ms","end_ms"))
        require(all(number(v) for v in (scheduled,start,end)) and scheduled<=start<end
                and (not schedule or scheduled>=schedule[-1]),"计划与实际时间无效")
        require(rps is None or math.isclose(scheduled,1000*i/rps,abs_tol=1e-6),"到达时间不符合声明速率")
        schedule.append(float(scheduled))
        released=x["release_ms"]
        require(number(released) and scheduled<=released<=start, "进入客户端队列的时间无效")
        for k,computed in (("dispatch_lag_ms",released-scheduled),("client_queue_ms",start-released),
                           ("client_wait_ms",start-scheduled)):
            require(number(x[k]) and math.isclose(x[k],computed,abs_tol=1e-6), "客户端等待记录自相矛盾")
        dispatch.append(released-scheduled)
        queue.append(start-released)
        waits.append(start-scheduled)
        events.extend([(start,1),(end,-1)])
        require(type(x["ok"]) is bool and type(x.get("retried",False)) is bool,"成功或重试状态无效")
        if x.get("retried"):
            counts["retried"]+=1
        if not x["ok"]:
            counts["failed"]+=1
            why=x.get("failure")
            failures[why if isinstance(why,str) and re.fullmatch("[A-Za-z0-9_]{1,64}",why) else "unknown"]+=1
            continue
        first, gap, chunks=x["first_visible_ms"],x["max_gap_ms"],x["visible_chunks"]
        require(number(first) and start<=first<=end and positive(chunks)
                and ((chunks==1 and gap is None) or (chunks>1 and number(gap) and gap<=end-first+1e-6)),
                "首个可见段或流式间隔信息无效")
        require(x["finish"] in ("stop","length") and type(x["repeat"]) is bool
                and positive(x["output_tokens"]) and x["output_tokens"]<=x["target"]
                and (x["finish"]!="length" or x["output_tokens"]==x["target"]),
                "响应停止状态或 token 数无效")
        if x.get("server_model_sha") is None:
            counts["unknown_server"]+=1
        else:
            require(digest(x["server_model_sha"]),"服务模型标识无效")
            models.add(x["server_model_sha"])
        require(digest(x["answer_sha256"]) and number(x["first_ms"]) and start<=x["first_ms"]<=first,
                "缺少回答摘要或首段时序异常")
        output_tokens += x["output_tokens"]
        firsts.append(first-scheduled)
        totals.append(end-scheduled)
        if gap is not None:
            gaps.append(gap)
        correct=x.get("correct")
        require(correct is None or type(correct) is bool,"判分必须为布尔值")
        if correct is None:
            counts["unscored"]+=1
        elif not correct:
            counts["wrong"]+=1
        else:
            counts["correct"]+=1
        flags=dict(capped=x["finish"]=="length",repeated=x["repeat"],
                   late_first=cap["first_ms"] is not None and firsts[-1]>cap["first_ms"],
                   late_total=cap["total_ms"] is not None and totals[-1]>cap["total_ms"],
                   stalled=cap["gap_ms"] is not None and gap is not None and gap>cap["gap_ms"])
        counts.update(k for k,flag in flags.items() if flag)
        if latency_budget and not (flags["late_first"] or flags["late_total"] or flags["stalled"]):
            counts["on_time"]+=1
        if not any(flags.values()) and not x.get("retried"):
            counts["clean"]+=1
            if timed and correct is True:
                counts["good"]+=1
    require(len(models)<=1 and len({k[3] for k in keys})==1,"本轮服务模型或生成上限改变")
    require(sha(json.dumps(schedule,separators=(",",":"),allow_nan=False))==client["schedule_sha"],
            "排期被修改或不完整")
    peak=active=0
    for _,delta in sorted(events):
        active+=delta
        peak=max(peak,active)
    require(peak<=run["concurrency"], "实际在途数超过客户端上限")
    wall=max(x["end_ms"] for x in rows)/1000
    require(wall>0,"本轮时长为零")
    n=len(rows)
    failure_pct=counts["failed"]*100/n
    scored=not counts["unscored"] and (client["scoring"]!="none" or len(firsts)>0)
    delivery = token_latencies(rows)
    if expected_generation.get("return_token_ids"):
        require(delivery["id_ttft_n"] == len(firsts), "成功请求缺少声明的 token ID 记录")
    correct=counts["correct"] if scored else None
    good=counts["good"] if scored and timed else None
    good_pct=100*good/n if good is not None else None
    reasons=[]
    if cap["min_good_pct"] is not None and good_pct is not None and good_pct<cap["min_good_pct"]:
        reasons.append("按时答对率低于目标")
    if cap["max_failure_pct"] is not None and failure_pct>cap["max_failure_pct"]:
        reasons.append("失败率超过预算")
    review=[]
    if not scored:
        review.append("评分缺失，每秒答对数未知")
    if client["scoring"]=="none" and scored:
        review.append("外部评分需核实评分器和版本")
    if counts["unknown_server"] or models-{client["model_sha"]}:
        review.append("服务端模型名需复核")
    if counts["retried"]:
        review.append("包含重试，不能证明单次服务能力")
    verdict="仅报告实测"
    if cap["min_good_pct"] is not None or cap["max_failure_pct"] is not None:
        verdict="未达标" if reasons else ("待核实" if review else "该轮满足指定指标")
    result=dict(round=run["round"],submitted=n,failed=counts["failed"],success=n-counts["failed"],
                output_tokens=output_tokens,tok_s=output_tokens/wall,success_per_s=len(firsts)/wall,
                on_time=counts["on_time"] if latency_budget else None,
                on_time_per_s=counts["on_time"]/wall if latency_budget else None,
                on_time_pct=100*counts["on_time"]/n if latency_budget else None,
                correct=correct,correct_pct=100*correct/n if correct is not None else None,
                correct_per_s=correct/wall if correct is not None else None,
                failed_pct=failure_pct,failures=dict(failures),events=dict(counts),wall_s=wall,
                dispatch_lag_p95_ms=percentile(dispatch,.95),client_queue_p95_ms=percentile(queue,.95),
                peak_inflight=peak,wait_p95_ms=percentile(waits,.95),first_p95_ms=percentile(firsts,.95),
                total_p95_ms=percentile(totals,.95),total_p99_ms=percentile(totals,.99),
                gap_p95_ms=percentile(gaps,.95),gap_coverage=len(gaps),good=good,good_pct=good_pct,
                good_per_s=good/wall if good is not None else None,
                cost_per_1000=cap["hourly_cost"]*wall*1000/(3600*good)
                if good and cap["hourly_cost"] is not None else None,
                result=verdict,reasons=reasons,review=review,**delivery)
    return result,sha(json.dumps(keys,separators=(",",":"))),models


def evaluate(runs, cap, frozen=None):
    checked, settings, model_names=[],None,set()
    for run in runs:
        item,work,models=assess(run,cap)
        if frozen is not None:
            split_eval.check_inputs(run,frozen)
        key=(work,run["client"],run["start_round"],run["planned_rounds"],run["concurrency"])
        if settings is None:
            settings=key
        require(key==settings,"轮间题目、配置、排期或构建改变，请按相同工作量分组")
        require(item["round"]==settings[2]+len(checked),"重复、缺失或乱序轮次")
        model_names.update(models)
        require(len(model_names)<=1,"跨轮服务模型发生变化")
        checked.append(item)
    require(checked and len(checked)==settings[3],"未完成全部计划轮次")
    return dict(holdout_sha256=split_eval.digest(frozen) if frozen is not None else None,
                inflight_cap=settings[4],rps=settings[1]["rps"],scoring=settings[1]["scoring"],
                workload=settings[0],build=settings[1]["build"],schedule_sha=settings[1]["schedule_sha"],
                limits=cap,rounds=checked,release_authorized=False)


def demo():
    schedule=[0.,100.,200.,300.,400.]
    rows=[]
    for i,t in enumerate(schedule):
        rows.append(dict(id=str(i),input_sha=sha(str(i)),input_tokens=3,target=64,output_tokens=4,
                         scheduled_ms=t,start_ms=t,first_visible_ms=t+50,end_ms=t+200,
                         ok=True,finish="stop",correct=True,repeat=False,visible_chunks=2,
                         max_gap_ms=80,server_model_sha=sha("toy")))
    rows[1].update(end_ms=850,max_gap_ms=600)
    rows[2].update(start_ms=500,first_visible_ms=530,end_ms=700)
    rows[3].update(ok=False,failure="TimeoutError",end_ms=1300,correct=None)
    rows[4].update(correct=False)
    for x in rows:
        x.update(first_ms=x["first_visible_ms"],answer_sha256=sha("toy-answer"),
                 release_ms=x["scheduled_ms"], dispatch_lag_ms=0,
                 client_wait_ms=x["start_ms"]-x["scheduled_ms"],client_queue_ms=x["start_ms"]-x["scheduled_ms"])
    client=dict(build="demo",timeout_s=10,generation=NATURAL.copy(),model_sha=sha("toy"),scoring="exact-strip-v1",labels_sha=sha("demo"),
                load="scheduled-arrival-v1",rps=10,schedule_sha=sha(json.dumps(schedule,separators=(",",":"))))
    return dict(requests=rows,mode="natural",round=1,start_round=1,planned_rounds=1,planned_count=5,
                concurrency=5,client=client)


def self_test():
    cap=limits(200,900,300,80,0,5)
    def check(run,budget=cap):
        return evaluate([run],budget)["rounds"][0]
    sample=demo()
    a=check(sample)
    require(a["on_time"]==2 and a["on_time_pct"]==40 and a["on_time_per_s"]==2/1.3,
            "latency-only goodput")
    require(a["good"]==1 and a["failed_pct"]==20 and a["events"]["stalled"]==1
            and a["result"]=="未达标" and a["events"]["late_first"]==1,"deadline check")
    raw=check(sample,limits())
    require(raw["good_pct"] is None and raw["on_time"] is None and raw["result"]=="仅报告实测" and not raw["review"]
            and raw["correct"]==3 and raw["correct_pct"]==60 and raw["correct_per_s"]==3/1.3
            and raw["tok_s"]==16/1.3 and raw["success_per_s"]==4/1.3
            and a["correct_per_s"]==raw["correct_per_s"],"unconstrained metrics")
    require(check(sample,limits(200,900,300))["result"]=="仅报告实测"
            and check(sample,limits(errors=20))["result"]=="该轮满足指定指标","explicit targets only")
    x=deepcopy(sample)
    x["requests"][0].pop("correct")
    require(check(x)["good"] is None and check(x)["on_time"]==2 and check(x,limits())["correct_per_s"] is None
            and check(x,limits())["result"]=="仅报告实测","missing scores")
    for issue in (dict(repeat=True),dict(retried=True),dict(finish="length",output_tokens=64)):
        x=demo()
        x["requests"][0].update(issue)
        require(check(x)["good"]==0 and check(x)["cost_per_1000"] is None,"false qualification")
    for mutate in (lambda x:x["requests"].pop(),lambda x:x.update(planned_rounds=3),
                   lambda x:x.update(mode="replay"),lambda x:x["client"].update(schedule_sha="x"),
                   lambda x:x["requests"][0].update(visible_chunks=1),
                   lambda x:x["client"]["generation"].update(ignore_eos=True),
                   lambda x:x["requests"][2].update(client_queue_ms=0),
                   lambda x:x["requests"][1].update(id="0"),lambda x:x["requests"][1].update(end_ms=5)):
        x=demo()
        mutate(x)
        try:
            check(x)
        except ValueError:
            continue
        raise ValueError("accepted bad run")
    rows=[dict(id=str(i),prompt_token_ids=[i]*3,expected_text="yes") for i in range(5)]
    for r,x in zip(rows,sample["requests"]):
        x["input_sha"]=split_eval.digest(r["prompt_token_ids"])
    sample["client"]["labels_sha"]=sha(json.dumps(["yes"]*5))
    require(evaluate([sample],cap,rows)["holdout_sha256"]==split_eval.digest(rows),"holdout")
    for changed in (rows[::-1],[dict(rows[0],expected_text="no"),*rows[1:]]):
        try:
            evaluate([sample],cap,changed)
        except ValueError:
            continue
        raise ValueError("验收题错配未检出")
    print("PASS · 服务期限、缺分、失败、重复、并发与排期复核")


def render(report):
    def f(v):
        return "—" if v is None else f"{v:.2f}"
    if report["holdout_sha256"]:
        print("实际输入已与冻结验收清单核对。历史使用情况需独立确认。")
    else:
        print("未核对冻结验收清单。")
    limits=report["limits"]
    timed=limits["first_ms"] is not None and limits["total_ms"] is not None
    judged=limits["min_good_pct"] is not None or limits["max_failure_pct"] is not None
    header=["轮次","请求","失败","输出 token/s","成功/s","答对/s","等待 P95 ms","首段 P95 ms","全程 P95 ms"]
    if timed:
        header.extend(["按时答对","有效回答/s"])
    if judged:
        header.append("结论")
    print("| " + " | ".join(header) + " |")
    print("|" + "---:|"*len(header))
    for x in report["rounds"]:
        cells=[x["round"],x["submitted"],x["failed"],f(x["tok_s"]),f(x["success_per_s"]),
               "未知" if x["correct_per_s"] is None else f(x["correct_per_s"]),
               f(x["wait_p95_ms"]),f(x["first_p95_ms"]),f(x["total_p95_ms"])]
        if timed:
            good="未知" if x["good"] is None else f'{x["good"]}/{x["submitted"]}'
            cells.extend([good,f(x["good_per_s"])])
        if judged:
            cells.append(x["result"])
        print("| " + " | ".join(map(str,cells)) + " |")
    for x in report["rounds"]:
        ev=x["events"]
        if x["on_time"] is not None:
            print(f'- 第 {x["round"]} 轮按时完成 {x["on_time"]}/{x["submitted"]}，'
                  f'每秒 {f(x["on_time_per_s"])} 次。此项只看成功和时限，未按正确性筛选。')
        if x["id_ttft_n"]:
            print(f'- 第 {x["round"]} 轮从发出到首个输出 ID 的 P95 为 {f(x["id_ttft_p95_ms"])} ms，'
                  f'客户端 TPOT P95 为 {f(x["client_tpot_p95_ms"])} ms/token，'
                  f'TPOT 样本 {x["client_tpot_n"]}/{x["success"]}，首包多 ID {x["bundled_first_n"]} 条，'
                  f'核实输入 ID {x["prompt_ids_verified_n"]}/{x["success"]}。')
        print(f'- 第 {x["round"]} 轮。触顶 {ev.get("capped",0)}，疑似重复 {ev.get("repeated",0)}，'
              f'缺分 {ev.get("unscored",0)}，有间隔记录 {x["gap_coverage"]}，间隔 P95 为 {f(x["gap_p95_ms"])} ms。')
        for key,flag,label in (("first_ms","late_first","首段"),("total_ms","late_total","全程"),
                               ("gap_ms","stalled","最长停顿")):
            if limits[key] is not None:
                print(f'- 第 {x["round"]} 轮{label}超时 {ev.get(flag,0)} 条。')
        if x["reasons"] or x["review"]:
            print(f'- 第 {x["round"]} 轮。'+"，".join(x["reasons"]+x["review"]))
        if x["cost_per_1000"] is not None:
            print(f'- 第 {x["round"]} 轮每千次合格回答的资源成本估算为 {f(x["cost_per_1000"])}，币种沿用输入。')
    print("等待含客户端调度和排队。响应分位数和输出量只含成功请求。每秒速率用整轮时长计算，包含失败耗时。")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("log",type=Path,nargs="?")
    group.add_argument("--self-test",action="store_true")
    group.add_argument("--demo",action="store_true")
    parser.add_argument("--json",action="store_true")
    parser.add_argument("--data",type=Path)
    parser.add_argument("--manifest",type=Path)
    for k in ("first-ms","total-ms","gap-ms","min-good-pct","max-failure-pct","hourly-cost"):
        parser.add_argument("--"+k,type=float)
    args=parser.parse_args()
    if bool(args.data)!=bool(args.manifest) or (args.data and not args.log):
        parser.error("--data 与 --manifest 须配合实测记录使用")
    try:
        if args.self_test:
            self_test()
            return
        cap=limits(args.first_ms,args.total_ms,args.gap_ms,args.min_good_pct,args.max_failure_pct,args.hourly_cost)
        if args.demo:
            report=evaluate([demo()],cap)
            report["synthetic"]=True
            if not args.json:
                print("合成演示，未访问真实服务。")
        else:
            with args.log.open(encoding="utf-8-sig") as src:
                frozen=split_eval.frozen_inputs(args.data,args.manifest) if args.data else None
                report=evaluate((json.loads(line,object_pairs_hook=unique_fields,parse_constant=invalid_constant)
                                 for line in src),cap,frozen)
        if args.json:
            print(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2))
        else:
            render(report)
    except (OSError,KeyError,TypeError,ValueError,AttributeError,OverflowError,RecursionError) as exc:
        parser.error(f"不能核算本轮服务指标 {exc}")


if __name__=="__main__":
    main()
