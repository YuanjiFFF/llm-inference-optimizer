#!/usr/bin/env python3
"""One local /v1/chat/completions image request. Dry run unless --send is explicit.
Sends original files (including metadata). Use redacted copies and --prompt-file
for private inputs. Only summaries go to stdout. Python 3.10+, standard library.
"""
import argparse
import base64
import binascii
import hashlib
import http.client
import io
import json
import os
import re
import socket
import stat
import struct
import sys
import threading
import time

if __package__:
    from .probe import decode_frame, require, sha
else:
    from probe import decode_frame, require, sha

MIB = 1024 * 1024
ORIGIN = re.compile(r"http://(127\.0\.0\.1|\[::1\]):([0-9]{1,5})/?")


def endpoint(url):
    m = ORIGIN.fullmatch(url)
    require(m and 1 <= int(m[2]) <= 65535, "loopback_origin_required")
    return m[1].strip("[]"), int(m[2])


def read_local(path, cap):
    # Check the spelling before any filesystem access (including UNC lookups).
    raw = os.fspath(path)
    require(not raw.replace("\\", "/").startswith("//"), "unc_path_rejected")
    flags = os.O_RDONLY
    for flag in ("O_NOFOLLOW", "O_NONBLOCK", "O_NOCTTY", "O_BINARY"):
        flags |= getattr(os, flag, 0)
    # Systems without O_NOFOLLOW need a separate link/identity check.
    before = None
    if not hasattr(os, "O_NOFOLLOW"):
        before = os.lstat(raw)
        require(stat.S_ISREG(before.st_mode), "regular_file_required")
    fd = os.open(raw, flags)
    try:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode) and (before is None or os.path.samestat(before, info)),
                "regular_file_required")
        require(0 < info.st_size <= cap, "empty_or_oversize_file")
        with os.fdopen(fd, "rb", closefd=False, buffering=0) as f:
            data = f.read(cap + 1)
        require(len(data) == info.st_size, "file_changed_or_short_read")
    finally:
        os.close(fd)
    require(0 < len(data) <= cap, "empty_or_oversize_file")
    return data


def image_info(data):
    """Bound dimensions from headers only. No local decoding or resizing."""
    if data.startswith(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"):
        p, pixels = 8, False
        view = memoryview(data)
        # Match real chunk types, never a coincidental 'acTL' in compressed pixels.
        while p + 12 <= len(data):
            size, tag = struct.unpack_from(">I4s", data, p)
            end = p + 12 + size
            require(end <= len(data) and (tag != b"IHDR" or p == 8), "bad_png_chunk")
            require(tag not in (b"acTL", b"fcTL", b"fdAT"), "animated_png_unsupported")
            require(binascii.crc32(view[p+4:end-4]) == struct.unpack_from(">I", data, end-4)[0],
                    "bad_png_crc")
            if tag == b"IDAT" and size:
                pixels = True
            if tag == b"IEND":
                require(size == 0 and pixels and end == len(data), "bad_png_end")
                return "image/png", *struct.unpack_from(">II", data, 16)
            p = end
        raise ValueError("bad_png_end")
    if data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9"):
        # Walk length-delimited metadata; don't use a thumbnail's dimensions.
        p = 2
        while p < len(data) and data[p] == 255:
            while p < len(data) and data[p] == 255:
                p += 1
            if p + 3 > len(data) or data[p] in (0xDA, 0xD9):
                break
            size = int.from_bytes(data[p+1:p+3], "big")
            if size < 2 or p + 1 + size > len(data):
                break
            if data[p] in (0xC0, 0xC1, 0xC2) and size >= 11:
                h, w = struct.unpack_from(">HH", data, p + 4)
                return "image/jpeg", w, h
            p += 1 + size
    raise ValueError("expected_png_or_jpeg")


def prepare(args, *, rendered=None):
    """Build one request from ordered files or lazily rendered PDF page bytes."""
    if rendered is None:
        require(1 <= len(args.image) <= 8, "expected_1_to_8_images")
    require(1 <= args.limit <= 16384 and 1 <= args.timeout <= 600, "bad_limit_or_timeout")
    require(args.model.strip() and len(args.model) <= 512, "bad_model")
    prompt = args.prompt if args.prompt is not None else read_local(args.prompt_file, 65536).decode("utf-8-sig")
    require(prompt.strip() and len(prompt.encode()) <= 65536, "bad_prompt")
    expected = None
    if args.expected_file is not None:
        expected = read_local(args.expected_file, 65536).decode("utf-8-sig").strip()
        require(expected, "blank_expected_answer")
    parts, images = [], []
    size = pixels = 0
    sources = args.image if rendered is None else rendered
    for source in sources:
        require(len(images) < 8, "expected_1_to_8_images")
        cap = min(8 * MIB, 16 * MIB - size)
        data = read_local(source, cap) if rendered is None else source
        require(0 < len(data) <= cap, "empty_or_oversize_file")
        mime, w, h = image_info(data)
        pixels += w * h
        require(0 < w <= 32768 and 0 < h <= 32768 and pixels <= 64000000, "pixel_limit")
        size += len(data)
        images.append(dict(mime=mime, width=w, height=h, bytes=len(data)))
        url = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
        parts.append(dict(type="image_url", image_url=dict(url=url)))
    require(images, "expected_1_to_8_images")
    parts.append(dict(type="text", text=prompt))
    req = dict(model=args.model, messages=[dict(role="user", content=parts)],
               temperature=0, n=1, max_tokens=args.limit, stream=True, stream_options=dict(include_usage=True))
    body = json.dumps(req, ensure_ascii=False, separators=(",", ":")).encode()
    meta = dict(images=images, image_bytes=size, body_bytes=len(body), max_tokens=args.limit,
                request_sha256=hashlib.sha256(body).hexdigest(), model_sha256=sha(args.model),
                scoring="exact-strip-v1" if expected is not None else "none")
    return body, meta, expected


def frames(stream):
    """Parse UTF-8 SSE data events, never treating fragments as tokens."""
    parts = []
    remaining = 8 * MIB
    for _ in range(100000):
        line = stream.readline(256 * 1024 + 1)
        if not line:
            raise ValueError("missing_done")
        remaining -= len(line)
        require(remaining >= 0 and len(line) <= 256 * 1024, "oversize_stream")
        line = line.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            parts.append(line[5:].lstrip(" "))
        elif not line and parts:
            yield "\n".join(parts)
            parts.clear()
    raise ValueError("too_many_lines")


def update_usage(usage, current, limit):
    require(isinstance(current, dict), "bad_usage")
    for k, old in usage.items():
        if k in current:
            v = current[k]
            require(type(v) is int and v >= 0, "bad_usage")
            require(old is None or (v == old if k == "prompt_tokens" else v >= old), "usage_conflict")
            usage[k] = v
    prompt, out, total = (usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
    require(out is None or out <= limit, "output_over_limit")
    if None not in (prompt, out, total):
        require(total == prompt + out, "usage_total_mismatch")


def result():
    return dict(ok=False, failure=None, first_visible_ms=None, e2e_ms=None, finish=None,
                truncated=None, correct=None, answer_sha256=None, single_digit_string_match=None,
                model_matches=None, model_review_required=True, throughput_eligible=False,
                usage=dict(prompt_tokens=None, completion_tokens=None, total_tokens=None))


def consume(stream, row, begin, expected, limit, model):
    chunks, identities = [], {}
    final_usage = False
    for frame in frames(stream):
        received_ms = (time.perf_counter() - begin) * 1000
        if frame.strip() == "[DONE]":
            row["done_ms"] = received_ms
            break
        event = decode_frame(frame)
        require(isinstance(event, dict) and event.get("error") is None, "server_error")
        for k in ("id", "model"):
            v = event.get(k)
            if v is not None:
                require(isinstance(v, str) and v.strip() and identities.setdefault(k, v) == v, "stream_changed")
        if event.get("usage") is not None:
            update_usage(row["usage"], event["usage"], limit)
        choices = event.get("choices", [])
        require(isinstance(choices, list) and len(choices) <= 1, "multiple_choices")
        for choice in choices:
            require(isinstance(choice, dict) and type(choice.get("index", 0)) is int
                    and choice.get("index", 0) == 0, "bad_choice")
            delta = choice.get("delta", {})
            require(isinstance(delta, dict) and not delta.get("tool_calls"), "unsupported_delta")
            text = delta.get("content")
            if text is not None:
                require(isinstance(text, str) and not row["finish"], "invalid_fragment")
                if text.strip() and row["first_visible_ms"] is None:
                    row["first_visible_ms"] = received_ms
                chunks.append(text)
            reason = choice.get("finish_reason")
            if reason is not None:
                require(not row["finish"], "duplicate_finish")
                # Never echo arbitrary server strings in the report.
                row["finish"] = reason if reason in ("stop", "length", "content_filter", "tool_calls") else "other"
                row["truncated"] = reason == "length"
        if row["finish"] and event.get("usage") is not None:
            final_usage = all(k in event["usage"] for k in ("prompt_tokens", "completion_tokens"))
    if "model" in identities:
        row["model_matches"] = identities["model"] == model
        row["model_review_required"] = not row["model_matches"]
    require(row["finish"] is not None, "missing_finish")
    require(row["finish"] in ("stop", "length"), "unsupported_finish")
    text = "".join(chunks)
    row["answer_sha256"] = sha(text) if text else None
    require(not row["truncated"], "truncated")
    require(text.strip(), "no_visible_text")
    require(row["usage"]["completion_tokens"] != 0, "zero_completion_tokens")
    if expected is not None:
        # Diagnostic for digit-only identifiers. Not a numerical or semantic scorer.
        if re.fullmatch(r"[0-9]+",expected):
            row["single_digit_string_match"] = re.findall(r"\d+",text) == [expected]
        row["correct"] = text.strip() == expected
        require(row["correct"], "answer_mismatch")
    row["ok"] = True
    # A successful connection alone cannot establish comparable token throughput.
    row["throughput_eligible"] = bool(row["model_matches"] and final_usage)


def send(args, body, expected, row, *, origin=None):
    # Direct socket to a literal loopback address. No URL handlers, proxy or redirects.
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if args.use_key:
        key = os.environ.get("LLM_PROBE_KEY", "")
        require(re.fullmatch(r"[!-~]{1,4096}", key), "missing_or_invalid_key")
        headers["Authorization"] = "Bearer " + key
    conn = http.client.HTTPConnection(*endpoint(args.url), timeout=args.timeout)
    begin = time.perf_counter()
    if origin is not None:
        row["dispatch_ms"] = (begin - origin) * 1000
    deadline = None
    try:
        conn.connect()
        # A socket I/O timeout alone does not stop an endless stream of heartbeats.
        sock = conn.sock
        def interrupt():
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        deadline = threading.Timer(max(0, args.timeout - (time.perf_counter() - begin)), interrupt)
        deadline.daemon = True
        deadline.start()
        conn.request("POST", "/v1/chat/completions", body, headers)
        with conn.getresponse() as response:
            require(response.status == 200, f"HTTP_{response.status}")
            require(response.headers.get_content_type() == "text/event-stream", "not_SSE")
            consume(response, row, begin, expected, args.limit, args.model)
    finally:
        row["e2e_ms"] = (time.perf_counter() - begin) * 1000
        if deadline:
            deadline.cancel()
        conn.close()
        if row["e2e_ms"] >= args.timeout * 1000:
            row.update(ok=False, failure="timeout", correct=None, throughput_eligible=False)
            raise TimeoutError


def self_test():
    image = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")
    require(image_info(image) == ("image/png", 1, 1), "png")
    require(endpoint("http://[::1]:8000/") == ("::1", 8000), "loopback")

    def extra_chunk(tag, value):
        chunk = struct.pack(">I", len(value)) + tag + value + struct.pack(">I", binascii.crc32(tag + value))
        return image[:33] + chunk + image[33:]

    require(image_info(extra_chunk(b"tEXt", b"key\0acTL")) == ("image/png", 1, 1), "png_metadata")
    try:
        image_info(extra_chunk(b"acTL", struct.pack(">II", 2, 0)))
    except ValueError as exc:
        require(str(exc) == "animated_png_unsupported", "wrong_apng_error")
    else:
        raise ValueError("accepted_apng")

    def check(events, expected="A"):
        stream = io.BytesIO()
        for event in events:
            value = event if isinstance(event, str) else json.dumps(event)
            stream.write(f"data: {value}\n\n".encode())
        stream.seek(0)
        row = result()
        try:
            consume(stream, row, time.perf_counter(), expected, 8, "target")
        except ValueError as exc:
            row["failure"] = str(exc)
        return row

    def part(text, reason=None):
        return dict(choices=[dict(delta=dict(content=text), finish_reason=reason)])

    data = [part(None), part(" "), part("A"), part("", "stop")]
    usage = dict(usage=dict(prompt_tokens=42, completion_tokens=2, total_tokens=44))
    ok = check([*data, dict(usage, model="target"), "[DONE]"])
    require(ok["ok"] and ok["correct"] and ok["first_visible_ms"] is not None
            and ok["model_matches"] and not ok["model_review_required"] and ok["throughput_eligible"]
            and ok["answer_sha256"] == sha(" A") and ok["usage"] == usage["usage"], "valid")
    missing = check([*data, dict(model="target"), "[DONE]"], None)
    require(missing["ok"] and missing["usage"]["completion_tokens"] is None
            and not missing["throughput_eligible"] and missing["correct"] is None, "usage")
    for answer,matched in (("Record 082463",True),("082463.",True),("82463",False),("082463 12",False)):
        row=check([part(answer,"stop"),"[DONE]"],"082463")
        require(row["single_digit_string_match"] is matched and not row["correct"] and not row["ok"],
                "identifier_diagnostic_must_not_relax_scoring")
    for alias, matched in (("private-alias", False), (None, None)):
        row = check([*data, dict(usage, model=alias), "[DONE]"])
        require(row["ok"] and row["model_matches"] is matched and row["model_review_required"]
                and not row["throughput_eligible"] and "private-alias" not in json.dumps(row), "model_alias")
    for events, code in ((data, "missing_done"), ([*data[:-1], "[DONE]"], "missing_finish"),
                         ([part(" ", "stop"), "[DONE]"], "no_visible_text"),
                         ([part("A", "length"), "[DONE]"], "truncated"),
                         ([part("B", "stop"), "[DONE]"], "answer_mismatch"),
                         ([*data, part("B"), "[DONE]"], "invalid_fragment"),
                         ([*data, dict(usage=dict(completion_tokens=True)), "[DONE]"], "bad_usage")):
        require(check(events)["failure"] == code, code)
    print("PASS · 离线图文请求、可见内容、计数、截断和严格答案核验")
    return 0


def main():
    if sys.argv[1:] == ["--self-test"]:
        return self_test()
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, epilog="Offline checks: --self-test")
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="http://127.0.0.1:PORT or http://[::1]:PORT")
    parser.add_argument("--image", action="append", required=True,
                        help="repeat for ordered PNG/JPEGs, 1–8 images, 8 MiB each, 16 MiB / 64 MP total")
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt")
    prompt.add_argument("--prompt-file", help="UTF-8, up to 64 KiB")
    parser.add_argument("--expected-file", help="local exact match after strip, UTF-8 up to 64 KiB")
    parser.add_argument("--limit", type=int, default=512, help="max output tokens, 1–16384")
    parser.add_argument("--timeout", type=int, default=120, help="seconds, 1–600")
    parser.add_argument("--use-key", action="store_true", help="include LLM_PROBE_KEY as a bearer token")
    parser.add_argument("--send", action="store_true", help="send one original request to the local server")
    args = parser.parse_args()
    row = dict(mode="vision" if args.send else "dry_run", ok=False, failure=None)
    status = 2
    try:
        endpoint(args.url)
        start = time.perf_counter()
        body, meta, expected = prepare(args)
        row.update(meta, preprocess_ms=(time.perf_counter() - start) * 1000)
        if args.send:
            status = 1
            row.update(result())
            send(args, body, expected, row)
        row["ok"] = True
        status = 0
    except Exception as exc:
        # Filter OS paths, JSON excerpts, header values and arbitrary server text.
        code = str(exc) if type(exc) is ValueError else type(exc).__name__
        row["failure"] = row.get("failure") or (code if re.fullmatch("[A-Za-z0-9_]{1,64}", code) else "client_error")
        row["ok"] = False
        if args.send:
            row["throughput_eligible"] = False
    print(json.dumps(row, allow_nan=False))
    return status


if __name__ == "__main__":
    sys.exit(main())
