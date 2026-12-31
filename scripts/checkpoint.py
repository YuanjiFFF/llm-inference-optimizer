#!/usr/bin/env python3
"""Audit local Safetensors headers and an optional Transformers index, offline.

Never import the framework or deserialize tensor values. Only storage layout is
checked. See github.com/huggingface/safetensors and its safetensors/src/tensor.rs,
and huggingface.co/docs/transformers/main/en/big_models for the index layout.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import stat
import sys
from tempfile import TemporaryDirectory

SINGLE = "model.safetensors"
INDEX = SINGLE + ".index.json"
MIB = 1024 * 1024
MAX_HEADER, MAX_INDEX, MAX_TOTAL = 8 * MIB, 16 * MIB, 64 * MIB
MAX_SHARDS, MAX_TENSORS = 1024, 100_000
BITS = {tag: width for width, tags in (
    (4, "F4"), (6, "F6_E2M3 F6_E3M2"),
    (8, "BOOL U8 I8 F8_E5M2 F8_E4M3 F8_E8M0 F8_E4M3FNUZ F8_E5M2FNUZ"),
    (16, "F16 BF16 U16 I16"), (32, "F32 U32 I32"), (64, "F64 U64 I64 C64")
) for tag in tags.split()}


class AuditError(Exception):
    def __init__(self, reason, status="failed"):
        super().__init__(reason)
        self.status = status


def require(test, reason, status="failed"):
    if not test:
        raise AuditError(reason, status)


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate_json_key")
    return result


def integer(token):
    require(len(token) <= 20, "oversized_integer")
    return int(token)


def invalid_number(_):
    raise AuditError("invalid_number")


def decode(raw):
    # Restrict container overhead even for adversarial, minified JSON.
    require(raw.count(b"{") <= MAX_TENSORS + 4 and raw.count(b"[") <= 2 * MAX_TENSORS + 4
            and raw.count(b",") <= 1_000_000, "json_budget", "incomplete")
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=unique,
                       parse_int=integer, parse_constant=invalid_number)
    require(isinstance(value, dict), "expected_object")
    return value


def plain(st):
    return not stat.S_ISLNK(st.st_mode) and not (getattr(st, "st_file_attributes", 0)
                                                & stat.FILE_ATTRIBUTE_REPARSE_POINT)


@contextmanager
def directory(folder):
    # Pin each component on POSIX. On Windows reject reparse points, then
    # compare lstat and fstat identities before the first read.
    require(str(folder).strip(), "empty_path", "incomplete")
    path = Path(folder)
    require(".." not in path.parts, "parent_component")
    if os.name == "nt":
        require(not path.is_reserved() and not path.drive.startswith("\\\\")
                and (not path.drive or path.is_absolute()), "nonlocal_model_path")
    path = path.absolute()
    fd = None
    try:
        current = Path(path.anchor)
        for part in (path.anchor, *path.parts[1:]):
            current = current / part
            if os.name == "posix" and hasattr(os, "O_NOFOLLOW"):
                flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
                opened = os.open(part, flags, dir_fd=fd)
                if fd is not None:
                    os.close(fd)
                fd = opened
            else:
                st = current.lstat()
                require(plain(st) and stat.S_ISDIR(st.st_mode), "unsafe_directory")
        yield path, fd
    finally:
        if fd is not None:
            os.close(fd)


def file_stat(root, name):
    path, fd = root
    try:
        st = os.stat(name, dir_fd=fd, follow_symlinks=False) if fd is not None else (path/name).lstat()
    except FileNotFoundError:
        return None
    require(plain(st) and stat.S_ISREG(st.st_mode), "not_regular_file")
    return st


@contextmanager
def local_file(root, name):
    path, fd = root
    before = file_stat(root, name)
    require(before is not None, "missing_shard", "incomplete")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    flags |= getattr(os, "O_BINARY", 0)
    handle = os.open(name, flags, dir_fd=fd) if fd is not None else os.open(path/name, flags)
    # No buffered reader: reading a small header must not prefetch tensor bytes.
    with os.fdopen(handle, "rb", buffering=0) as stream:
        def unchanged():
            now = os.fstat(handle)
            require(os.path.samestat(before, now) and stat.S_ISREG(now.st_mode)
                    and now.st_size == before.st_size and now.st_mtime_ns == before.st_mtime_ns,
                    "file_changed", "incomplete")
        unchanged()
        yield stream, before.st_size
        unchanged()


def exact(stream, size):
    data = stream.read(size)
    require(data is not None and len(data) == size, "truncated_header")
    return data


def shard_index(root):
    single, indexed = file_stat(root, SINGLE), file_stat(root, INDEX)
    require(single is None or indexed is None, "ambiguous_layout", "incomplete")
    if indexed is None:
        require(single is not None, "missing_default_checkpoint", "incomplete")
        return {SINGLE: None}, None
    with local_file(root, INDEX) as (src, size):
        require(size <= MAX_INDEX, "index_budget", "incomplete")
        obj = decode(exact(src, size))
    mapping, meta = obj.get("weight_map"), obj.get("metadata", {})
    require(isinstance(mapping, dict) and mapping and isinstance(meta, dict), "invalid_index")
    require(len(mapping) <= MAX_TENSORS, "tensor_budget", "incomplete")
    if "total_size" in meta:
        require(type(meta["total_size"]) is int and meta["total_size"] >= 0, "invalid_total_size")
    groups = {}
    for key, shard in mapping.items():
        require(key and key != "__metadata__" and len(key) <= 512, "invalid_index_key")
        require(isinstance(shard, str) and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.+-]{0,218}\.safetensors", shard)
                and ".." not in shard and not Path(shard).is_reserved(), "unsafe_shard_name")
        groups.setdefault(shard, set()).add(key)
        require(len(groups) <= MAX_SHARDS, "shard_budget", "incomplete")
    return groups, meta.get("total_size")


def header(src, size, available):
    n = int.from_bytes(exact(src, 8), "little")
    require(n <= min(MAX_HEADER, available), "header_budget", "incomplete")
    require(2 <= n <= size - 8, "invalid_header_size")
    raw = exact(src, n)
    require(raw.startswith(b"{") and raw.rstrip(b" ").endswith(b"}"), "invalid_header_padding")
    obj = decode(raw)
    meta = obj.pop("__metadata__", {})
    require(isinstance(meta, dict) and all(isinstance(v, str) for v in meta.values()), "bad_metadata")
    require(obj, "empty_shard")
    return obj, n, size - n - 8


def tensor(entry):
    require(isinstance(entry, dict) and set(entry) == {"dtype", "shape", "data_offsets"}, "bad_tensor")
    dtype, shape, offsets = entry["dtype"], entry["shape"], entry["data_offsets"]
    require(isinstance(dtype, str) and dtype, "bad_dtype")
    require(dtype in BITS, "unsupported_dtype", "incomplete")
    require(isinstance(shape, list), "bad_shape")
    require(len(shape) <= 32, "rank_budget", "incomplete")
    require(isinstance(offsets, list) and len(offsets) == 2
            and all(type(i) is int and 0 <= i < 2**64 for i in offsets), "bad_offsets")
    nbits = BITS[dtype]
    for dim in shape:
        require(type(dim) is int and 0 <= dim < 2**64, "bad_dimension")
        nbits *= max(1, dim)
        require(nbits < 2**64, "dimension_overflow")
    if 0 in shape:
        nbits = 0
    begin, end = offsets
    require(nbits % 8 == 0 and end - begin == nbits // 8, "shape_size_mismatch")
    return dtype, shape, (begin, end)


def safe_key(name):
    return (re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.+-]{0,511}", name) and ".." not in name
            and not re.search(r"(?i)(?:sk-|gh[pousr]_|github_pat_|hf_|AKIA)[\w-]{8,}", name))


def scan(root, shapes):
    groups, expected = shard_index(root)
    total = used = count = unusual = 0
    counts, named, kinds = Counter(), {}, {}
    for filename, keys in groups.items():
        with local_file(root, filename) as (src, size):
            entries, n, payload = header(src, size, MAX_TOTAL - used)
        used += n
        count += len(entries)
        require(count <= MAX_TENSORS, "tensor_budget", "incomplete")
        require(keys is None or entries.keys() == keys, "index_header_disagree")
        spans = []
        for name, entry in entries.items():
            require(name and len(name) <= 512, "invalid_tensor_name")
            dtype, shape, span = tensor(entry)
            spans.append(span)
            counts[dtype] += 1
            unusual += int(not shape or 0 in shape)
            if shapes:
                require(safe_key(name), "unsafe_shape_export", "incomplete")
                named[name], kinds[name] = shape, dtype
        position = 0
        for begin, end in sorted(spans):
            require(begin == position, "overlap_or_gap")
            position = end
        require(position == payload, "payload_length_mismatch")
        total += position
    require(expected is None or expected == total, "index_size_mismatch")
    result = dict(status="verified_headers", shards=len(groups), tensors=count, payload_bytes=total,
                  dtype_counts=dict(counts), scalar_or_empty=unusual, index_size_checked=expected is not None)
    if shapes:
        result.update(checkpoint=named, dtypes=kinds)
    return result


def audit(folder, shapes=False):
    try:
        with directory(folder) as root:
            result = scan(root, shapes)
    except AuditError as exc:
        result = dict(status=exc.status, reason=str(exc))
    except (OSError, NotImplementedError):
        result = dict(status="incomplete", reason="inaccessible_or_unsafe_path")
    except (UnicodeError, ValueError, RecursionError, OverflowError):
        result = dict(status="failed", reason="malformed_data")
    result.update(scope="declared_headers_only", payload_checked=False, runtime_verified=False)
    return result

def self_test():
    from io import BytesIO
    with TemporaryDirectory() as d:
        root = Path(d).resolve()
        one, idx = root/SINGLE, root/INDEX
        a, b = "a.safetensors", "b.safetensors"
        x = dict(dtype="BF16", shape=[2, 2], data_offsets=[0, 8])
        y = dict(dtype="F32", shape=[], data_offsets=[0, 4])
        z = dict(dtype="F4", shape=[0], data_offsets=[0, 0])
        def raw(body, length):
            body = body.encode() if isinstance(body, str) else json.dumps(body).encode()
            return len(body).to_bytes(8, "little") + body + b"Z" * length
        def test(status, detail=False):
            info = audit(root, detail)
            if (info["status"] != status or "private" in json.dumps(info)
                    or (status != "verified_headers" or not detail) and "checkpoint" in info):
                raise AssertionError("unexpected audit result")
            return info
        ok = "verified_headers"
        test("incomplete")
        buf = raw({"x": x, "z": z, "__metadata__": {"secret": "private"}}, 8)
        src = BytesIO(buf)
        header(src, len(buf), MAX_TOTAL)
        if src.tell() != len(buf)-8:
            raise AssertionError("overread")
        one.write_bytes(buf)
        if test(ok)["scalar_or_empty"] != 1 or test(ok, True)["checkpoint"]["x"] != [2, 2]:
            raise AssertionError("bad shape export")
        for malformed in (buf[:-1], buf+b"X", raw('{"x":{},"x":{}}', 0), raw({"x":x,"y":y},12),
                          raw({"x":dict(x,shape=[3])},8), raw({"x":dict(x,shape=[False])},0),
                          raw({"x":dict(x,data_offsets=[1,9])},9), raw({"x":dict(x,dtype="F4",shape=[1])},0)):
            one.write_bytes(malformed)
            test("failed")
        one.write_bytes((MAX_HEADER+1).to_bytes(8,"little"))
        test("incomplete")
        one.write_bytes(raw({"../private":x},8))
        test(ok)
        test("incomplete", True)
        one.unlink()
        def index(first=a, size=12):
            idx.write_text(json.dumps(dict(weight_map={"x":first,"y":b},metadata={"total_size":size})),
                           encoding="utf-8")
        index()
        test("incomplete")
        (root/a).write_bytes(raw({"x":x},8))
        (root/b).write_bytes(raw({"y":y},4))
        r = test(ok, True)
        if (r["payload_bytes"],r["shards"],r["dtypes"]["y"]) != (12,2,"F32"):
            raise AssertionError("bad shard totals")
        for bad in ("../private.safetensors","/tmp/private.safetensors","bad.bin","C:\\private.safetensors"):
            index(bad)
            test("failed")
        index(size=10)
        test("failed")
        index()
        (root/b).write_bytes(raw({"x":x},8))
        test("failed")
        if os.name == "posix":
            (root/b).unlink()
            (root/b).symlink_to(root/a)
            test("failed")
            alias = root/"alias"
            alias.symlink_to(root, target_is_directory=True)
            if audit(alias)["status"] == ok:
                raise AssertionError("directory symlink followed")
    print("PASS · Safetensors synthetic headers, index, offsets, redaction, no read-ahead")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--model", metavar="DIR", help="含单文件或默认索引的本地目录")
    parser.add_argument("--shapes", action="store_true", help="额外输出本地 checkpoint 形状和 dtypes 映射")
    args = parser.parse_args()
    if args.self_test:
        if args.shapes:
            parser.error("--shapes requires --model")
        self_test()
        return 0
    result = audit(args.model, args.shapes)
    json.dump(result, sys.stdout, ensure_ascii=True, indent=2)
    print()
    return {"verified_headers":0, "incomplete":1, "failed":2}[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
