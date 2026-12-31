#!/usr/bin/env python3
"""Sequential local image and whole-document benchmark. Dry run unless --send.
Use only reviewed manifests and redacted files. PDF rendering requires PyMuPDF.
"""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path, PureWindowsPath
import sys
import time

if __package__:
    from . import vision_probe as vision
    from .probe import percentile, require, sha, unique_fields
else:
    import vision_probe as vision
    from probe import percentile, require, sha, unique_fields


def local_path(root, value):
    require(isinstance(value, str) and value.strip() and ":" not in value
            and not PureWindowsPath(value).anchor, "relative_path_required")
    parts = value.replace("\\", "/").split("/")
    require(all(p not in ("", ".", "..") for p in parts), "unsafe_path")
    item = root
    for part in parts:
        item = item / part
        require(not item.is_symlink(), "linked_file")
    require(item.resolve().is_relative_to(root), "unsafe_path")
    return item


def load_cases(path):
    lines = vision.read_local(path, 2 * vision.MIB).decode("utf-8-sig").splitlines()
    root = Path(path).resolve().parent
    cases, names = [], set()
    for line in lines:
        if not line.strip():
            continue
        case = json.loads(line, object_pairs_hook=unique_fields)
        require(isinstance(case, dict)
                and set(case) <= {"id", "images", "pdf", "prompt_file", "expected_file"}
                and ("pdf" in case) != ("images" in case), "bad_case")
        name = case.get("id")
        require(isinstance(name, str) and name.strip() and len(name) <= 128 and name not in names, "bad_id")
        names.add(name)
        files = case["images"] if "images" in case else [case["pdf"]]
        require(isinstance(files, list) and 1 <= len(files) <= 8, "bad_media_count")
        group = "pdf" if "pdf" in case else "image" if len(files) == 1 else "multi_image"
        cases.append(dict(id_sha256=sha(name), group=group,
                          files=[local_path(root, p) for p in files],
                          prompt=local_path(root, case.get("prompt_file")),
                          expected=local_path(root, case["expected_file"]) if "expected_file" in case else None))
    require(1 <= len(cases) <= 4096, "expected_1_to_4096_cases")
    return cases


def prepare_pdf(args, path, row):
    import pymupdf
    data = vision.read_local(path, 32 * vision.MIB)
    require(data.startswith(b"%PDF-"), "invalid_pdf")
    row["source_sha256"] = hashlib.sha256(data).hexdigest()
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        require(not doc.needs_pass and not doc.is_encrypted and 1 <= len(doc) <= 8
                and doc.permissions & pymupdf.PDF_PERM_COPY, "pdf_encrypted_restricted_or_page_count")

        def render():
            total = 0
            for page in doc:
                start = time.perf_counter()
                bounds = (page.rect * pymupdf.Matrix(args.dpi / 72, args.dpi / 72)).irect
                pixels = bounds.width * bounds.height
                total += pixels
                require(0 < pixels <= 16_000_000 and total <= 64_000_000
                        and max(bounds.width, bounds.height) <= 32768, "pixel_limit")
                png = page.get_pixmap(dpi=args.dpi, colorspace=pymupdf.csRGB, alpha=False).tobytes("png")
                row["render_ms"] += (time.perf_counter() - start) * 1000
                yield png

        row.update(render_ms=0., dpi=args.dpi)
        body, meta, expected = vision.prepare(args, rendered=render())
        require(len(meta["images"]) == len(doc), "missing_pages")
        return body, meta, expected


def request(case, args, turn, identities):
    row = dict(vision.result(), group=case["group"], id_sha256=case["id_sha256"],
               round=turn, scored=case["expected"] is not None, prepared=False, attempted=False)
    options = argparse.Namespace(**vars(args), prompt=None, prompt_file=case["prompt"],
                                 expected_file=case["expected"], image=case["files"])
    start = time.perf_counter()
    try:
        if case["group"] == "pdf":
            body, meta, expected = prepare_pdf(options, case["files"][0], row)
        else:
            body, meta, expected = vision.prepare(options)
        row.update(meta, n_images=len(meta["images"]))
        identity = (row.get("source_sha256"), meta["request_sha256"], sha(expected) if expected else None)
        require(identities.setdefault(row["id_sha256"], identity) == identity, "case_changed")
        row.update(prepared=True, preprocess_ms=(time.perf_counter() - start) * 1000)
        if args.send:
            row["attempted"] = True
            vision.send(options, body, expected, row, origin=start)
            require(row["model_matches"] is True, "unverified_model")
    except Exception as exc:
        code = str(exc) if type(exc) is ValueError else type(exc).__name__
        row.update(ok=False, throughput_eligible=False, failure=row.get("failure") or
                   (code if re.fullmatch(r"[A-Za-z0-9_]{1,64}", code) else "client_error"))
    row["wall_ms"] = (time.perf_counter() - start) * 1000
    if row["ok"]:
        row["full_first_ms"] = row["dispatch_ms"] + row["first_visible_ms"]
        row["full_e2e_ms"] = row["dispatch_ms"] + row["done_ms"]
    return row


def summarize(rows, mode, wall_s):
    dry = mode == "dry_run"
    n = len(rows)
    valid = [r for r in rows if r["ok"]]
    failed = sum(bool(r["failure"]) for r in rows)
    scored = all(r["scored"] for r in rows) and not dry
    correct = sum(r["correct"] is True for r in valid) if scored else None
    pages = sum(r["n_images"] for r in valid if r["group"] == "pdf")
    counts = not dry and len(valid) == n and all(r["throughput_eligible"] for r in valid)
    output = sum(r["usage"]["completion_tokens"] for r in valid) if counts else None
    stats = dict(submitted=n, prepared=sum(r["prepared"] for r in rows),
                 attempted=sum(r["attempted"] for r in rows), success=None if dry else len(valid),
                 failed=failed, truncated=sum(r["truncated"] is True for r in rows),
                 correct=correct, correct_pct=correct * 100 / n if scored else None,
                 correct_per_s=correct / wall_s if scored else None, wall_s=wall_s,
                 completed_pages=None if dry else pages, pages_per_s=None if dry else pages / wall_s,
                 output_tokens=output, output_tok_s=output / wall_s if counts else None)
    for name, key in (("preprocess", "preprocess_ms"), ("render", "render_ms"),
                      ("first_visible", "full_first_ms"), ("e2e", "full_e2e_ms"),
                      ("service", "done_ms"), ("all_wall", "wall_ms")):
        source = rows if name in ("preprocess", "render", "all_wall") else valid
        values = [r[key] for r in source if r.get(key) is not None]
        stats[name + "_n"] = len(values)
        for p in (50, 95):
            stats[f"{name}_p{p}_ms"] = percentile(values, p / 100)
    return stats


def report(rows, mode, wall_s):
    def group(items):
        return summarize(items, mode, sum(r["wall_ms"] for r in items) / 1000)
    return dict(kind="media", synthetic=mode == "synthetic", mode=mode, concurrency=1,
                summary=summarize(rows, mode, wall_s),
                rounds=[dict(round=n, **group([r for r in rows if r["round"] == n]))
                        for n in sorted({r["round"] for r in rows})],
                groups={key: group([r for r in rows if r["group"] == key])
                        for key in sorted({r["group"] for r in rows})},
                rows=rows)


def demo():
    rows = []
    for i, (group, prep, first, done) in enumerate([
            ("image", 10, 85, 150), ("multi_image", 30, 150, 300),
            ("pdf", 100, 210, 450), ("pdf", 120, 300, 530)]):
        ok = i != 3
        rows.append(dict(group=group, round=1, id_sha256=sha(str(i)), n_images=1 if not i else 2,
                         ok=ok, correct=ok, failure=None if ok else "answer_mismatch", truncated=False,
                         scored=True, prepared=True, attempted=True, preprocess_ms=prep, done_ms=done,
                         render_ms=prep - 15 if group == "pdf" else None, wall_ms=prep + done,
                         full_first_ms=prep + first, full_e2e_ms=prep + done, throughput_eligible=False))
    return report(rows, "synthetic", sum(r["wall_ms"] for r in rows) / 1000)


def self_test():
    item = demo()
    stats = item["summary"]
    require(stats["correct_pct"] == 75 and stats["completed_pages"] == 2
            and stats["e2e_p95_ms"] == 550 and stats["first_visible_p95_ms"] == 310
            and stats["failed"] == 1 and stats["e2e_n"] == 3 and stats["output_tok_s"] is None
            and math.isclose(stats["correct_per_s"], 3 / 1.69), "bad_media_summary")
    item["rows"][0]["scored"] = False
    require(summarize(item["rows"], "synthetic", 1.69)["correct"] is None, "partly_scored")
    print("PASS · 多图与整份扫描文档的计时、失败分母和缺分处理")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--self-test", action="store_true")
    source.add_argument("--demo", action="store_true")
    source.add_argument("--manifest")
    parser.add_argument("--model")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--limit", type=int, default=512)
    parser.add_argument("--dpi", type=int, default=144)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--send", action="store_true")
    parser.add_argument("--use-key", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.demo:
        result = demo()
    else:
        if not args.model or not args.model.strip() or not 1 <= args.rounds <= 20 or not 72 <= args.dpi <= 300:
            parser.error("Provide --model, 1 to 20 rounds and 72 to 300 DPI")
        try:
            vision.endpoint(args.url)
            cases = load_cases(args.manifest)
        except Exception as exc:
            parser.error(f"Invalid local manifest or URL ({type(exc).__name__}). Check paths and fields.")
        rows, identities = [], {}
        start = time.perf_counter()
        for turn in range(1, args.rounds + 1):
            for case in cases:
                rows.append(request(case, args, turn, identities))
        result = report(rows, "live" if args.send else "dry_run", time.perf_counter() - start)
        result["workload_sha256"] = (sha(json.dumps(list(identities.items()), separators=(",", ":")))
                                     if len(identities) == len(cases)
                                     and all(r["prepared"] for r in rows) else None)
    if args.json:
        print(json.dumps(result, allow_nan=False))
    else:
        print(f"mode={result['mode']}  concurrency=1")
        print("| Group | Cases | Prepared | Success | Failed | Correct | Pages | First P95 ms | E2E P95 ms |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, stats in [("all", result["summary"]), *result["groups"].items()]:
            fields = ["submitted", "prepared", "success", "failed", "correct", "completed_pages",
                      "first_visible_p95_ms", "e2e_p95_ms"]
            print("| " + " | ".join([name, *["—" if stats[k] is None else
                  f"{stats[k]:.2f}" if isinstance(stats[k], float) else str(stats[k]) for k in fields]]) + " |")
    return int(not result["synthetic"] and bool(result["summary"]["failed"]))


if __name__ == "__main__":
    sys.exit(main())
