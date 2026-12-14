#!/usr/bin/env python3
"""Compare private pinned Nano M1 traces word for word, with required coverage."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat


PROFILE = "nano-f9-256-v1"
WORD_WIDTH = {"u8": 1, "u16": 2, "u32": 4, "i32": 4, "u64": 8, "i64": 8, "gl64": 8, "i128": 16}
TENSOR_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_.]*\Z")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
CHUNK_BYTES = 1 << 20


def required_records():
    """Public Nano geometry. Each value is (word type, canonical shape)."""
    s = d = 256
    v, f, h, dh = 4096, 1024, 4, 64
    params, padded = 8_655_104, 8_912_896
    sd, sf, sh, ss, sv = (s, d), (s, f), (s, dh), (s, s), (s, v)
    records = {
        "inputs.tokens": ("u32", (s,)),
        "inputs.targets": ("u32", (s,)),
        "inputs.mask": ("u8", (s,)),
        "inputs.masters": ("u32", (params,)),
        "inputs.moment1": ("u32", (params,)),
        "inputs.moment2": ("u32", (params,)),
        "weights.codes": ("u8", (params,)),
        "weights.scales": ("i32", (57,)),
        "embedding.output": ("gl64", sd),
        "forward.causal_mask": ("gl64", ss),
        "forward.rope_cos": ("gl64", sh),
        "forward.rope_sin": ("gl64", sh),
        "head.residual": ("gl64", sd),
        "head.rms_scale": ("gl64", (s,)),
        "head.operand": ("gl64", sd),
        "head.logits": ("gl64", sv),
        "loss.row_max": ("i64", (s,)),
        "loss.centered": ("i64", sv),
        "loss.b2.numerator": ("u64", sv),
        "loss.b2.denominator": ("u64", (s,)),
        "loss.b2.probability": ("gl64", sv),
        "loss.numerator": ("u64", sv),
        "loss.denominator": ("u64", (s,)),
        "loss.b3.q24": ("u64", sv),
        "loss.dlogits": ("i64", sv),
        "backward.head.HN1": ("i64", (s * d,)),
        "backward.head.g_dU": ("i64", (v * d,)),
        "backward.emb.scatter": ("i64", (v * d,)),
        "optimizer.gradient": ("u32", (params,)),
        "optimizer.norm_squared": ("u32", (1,)),
        "optimizer.clip": ("u32", (1,)),
        "optimizer.floor_blocks": ("i32", (9, 8192)),
        "optimizer.weight_out": ("u32", (padded,)),
        "optimizer.moment1_out": ("u32", (padded,)),
        "optimizer.moment2_out": ("u32", (padded,)),
    }
    for layer in range(8):
        prefix = f"forward.l{layer}."
        for name, shape in {
            "attention.rms_scale": (s,), "attention.normed": sd, "attention.operand": sd,
            "attention.output": sd, "attention.residual": sd,
            "kv0.k_pre": sh, "kv0.k_rotated": sh, "kv0.k_operand": sh,
            "kv0.v_pre": sh, "kv0.v_operand": sh,
            "mlp.rms_scale": (s,), "mlp.normed": sd, "mlp.operand": sd,
            "mlp.gate": sf, "mlp.up": sf, "mlp.silu": sf, "mlp.silu_derivative": sf, "mlp.product": sf,
            "mlp.down_operand": sf, "mlp.down": sd, "mlp.residual": sd,
        }.items():
            records[prefix + name] = ("gl64", shape)
        for name, shape in {
            "attention.codes": sd, "kv0.k_codes": sh, "kv0.v_codes": sh,
            "mlp.codes": sd, "mlp.gate_codes": sf, "mlp.down_codes": sf,
        }.items():
            records[prefix + name] = ("u8", shape)
        for name in ("mlp.operand_shift", "mlp.down_shift"):
            records[prefix + name] = ("i32", (1,))
        for head in range(h):
            head_prefix = f"{prefix}h{head}."
            for name, shape in {
                "q_pre": sh, "q_rotated": sh, "q_operand": sh,
                "scores": ss, "scaled_scores": ss, "numerator": ss, "denominator": (s,),
                "av": sh, "context": sh,
            }.items():
                records[head_prefix + name] = ("gl64", shape)
            records[head_prefix + "q_codes"] = ("u8", sh)
        for name, count in {
            "N1": s * f, "N1b": s * f, "N2": s * d, "N3": s * d, "N6": s * d,
            "N7": h * s * s, "N9": h * s * dh, "N10": h * s * dh, "N11": h * s * dh,
            "N12": s * d, "N13": s * d, "N14": s * d, "u_lo": s * f, "ga": s * f, "gb": s * f,
            "gattn": s * d, "gx": s * d, "gqp": h * s * dh, "gkp": s * dh,
            "N4.n": s * d, "N4.dot": s, "N4.d1": s, "N4.coef2": s,
            "N15.n": s * d, "N15.dot": s, "N15.d1": s, "N15.coef2": s,
            "g_q": d * d, "g_k": dh * d, "g_v": dh * d, "g_o": d * d,
            "g_gate": f * d, "g_up": f * d, "g_down": d * f,
        }.items():
            records[f"backward.l{layer}.{name}"] = ("i64", (count,))
    return records


def private_file(directory, name):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    file = os.fdopen(fd, "rb")
    mode = os.fstat(fd).st_mode
    if not stat.S_ISREG(mode) or stat.S_IMODE(mode) & 0o077:
        file.close()
        raise ValueError(f"trace file must be a private regular file: {name}")
    return file


def load_manifest(directory, required):
    with private_file(directory, "manifest.json") as manifest:
        data = json.load(manifest)
    if not isinstance(data, dict) or data.get("format") != PROFILE or type(data.get("step")) is not int or data["step"] != 1:
        raise ValueError("manifest does not describe pinned Nano M1")
    if not isinstance(data.get("records"), list):
        raise ValueError("manifest has no record list")
    records = {}
    for row in data["records"]:
        if not isinstance(row, dict) or set(row) - {"name", "dtype", "shape", "frac"}:
            raise ValueError("invalid tensor record fields")
        name, dtype, dims = row.get("name"), row.get("dtype"), row.get("shape")
        if not isinstance(name, str) or not TENSOR_NAME.fullmatch(name) or name in records:
            raise ValueError("invalid or duplicate tensor record name")
        if not isinstance(dtype, str) or dtype not in WORD_WIDTH or not isinstance(dims, list) or not dims:
            raise ValueError(f"invalid shape or word type for {name}")
        if any(type(n) is not int or n < 1 for n in dims):
            raise ValueError(f"invalid dimension for {name}")
        if "frac" in row and type(row["frac"]) is not int:
            raise ValueError(f"invalid scale for {name}")
        if name in required and (dtype, tuple(dims)) != required[name]:
            raise ValueError(f"record {name} differs from the pinned shape or word type")
        records[name] = row
    return records, data.get("archive_sha256")


def compare_record(left, right, name, record):
    width = WORD_WIDTH[record["dtype"]]
    count = math.prod(record["shape"])
    size = count * width
    differences = 0
    with private_file(left, f"{name}.bin") as actual, private_file(right, f"{name}.bin") as reference:
        if any(os.fstat(f.fileno()).st_size != size for f in (actual, reference)):
            raise ValueError(f"wrong file size for {name}")
        for start in range(0, size, CHUNK_BYTES):
            length = min(CHUNK_BYTES, size - start)
            x, y = actual.read(length), reference.read(length)
            if len(x) != length or len(y) != length:
                raise ValueError(f"short read for {name}")
            if x != y:
                differences += sum(x[i:i + width] != y[i:i + width] for i in range(0, length, width))
        if actual.read(1) or reference.read(1):
            raise ValueError(f"file grew while reading {name}")
    return {"words": count, "different": differences}


def compare(actual, reference, archive=None, *, required=None):
    if required is None:
        required = required_records()
    open_dir = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY
    with ExitStack() as files:
        def private_dir(path):
            fd = os.open(path, open_dir)
            files.callback(os.close, fd)
            if stat.S_IMODE(os.fstat(fd).st_mode) & 0o077:
                raise ValueError("trace directories must be private")
            return fd

        left = private_dir(actual)
        left_records, recorded_archive = load_manifest(left, required)
        right_records = {}
        for path in reference:
            right = private_dir(path)
            records, _ = load_manifest(right, required)
            for name, row in records.items():
                if name in right_records:
                    raise ValueError(f"duplicate reference boundary across trace parts: {name}")
                right_records[name] = (right, row)
        missing_actual = sorted(required.keys() - left_records.keys())
        missing_reference = sorted(required.keys() - right_records.keys())
        rows = {}
        for name in sorted(left_records.keys() & right_records.keys()):
            right, record = right_records[name]
            if left_records[name] != record:
                raise ValueError(f"trace layouts or scales differ for {name}")
            rows[name] = compare_record(left, right, name, record)
    if archive is not None:
        if not isinstance(recorded_archive, str) or not SHA256.fullmatch(recorded_archive):
            raise ValueError("actual trace is missing a proof archive digest")
        with archive.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != recorded_archive:
                raise ValueError("proof archive differs from the trace's archive digest")
    differences = sum(row["different"] for row in rows.values())
    return {
        "format": PROFILE,
        "status": "different" if differences else "incomplete" if missing_actual or missing_reference else "equal",
        "archive_digest_checked": archive is not None,
        "required_boundaries": len(required),
        "compared_required_boundaries": len(required.keys() & rows.keys()),
        "missing_actual": missing_actual,
        "missing_reference": missing_reference,
        "compared_words": sum(row["words"] for row in rows.values()),
        "different_words": differences,
        "records": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actual", required=True, type=Path)
    parser.add_argument("--reference", required=True, action="append", type=Path)
    parser.add_argument("--proof-archive", type=Path)
    args = parser.parse_args()
    try:
        report = compare(args.actual, args.reference, args.proof_archive)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Nano M1 comparison refused: {error}\n")
    print(json.dumps(report, indent=2))
    return int(report["status"] != "equal")


if __name__ == "__main__":
    raise SystemExit(main())
