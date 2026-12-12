"""Benchmark VW01 against JSON and Protobuf-style packed wire encoding."""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import vw01_client  # noqa: E402


def _encode_varint(n: int) -> bytes:
    out = bytearray()
    while n >= 0x80:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def _decode_varint(buf: bytes, pos: int) -> tuple[int, int]:
    shift = 0
    val = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def encode_protobuf_wire(shape: list[int], data: list[float], model_id: str) -> bytes:
    """Minimal Protobuf wire-format message: field 1=model_id, 2=packed shape, 3=packed f32."""
    m_bytes = model_id.encode("utf-8")
    f1 = b"\x0a" + _encode_varint(len(m_bytes)) + m_bytes
    shape_bytes = b"".join(_encode_varint(d) for d in shape)
    f2 = b"\x12" + _encode_varint(len(shape_bytes)) + shape_bytes
    vec_bytes = struct.pack(f"<{len(data)}f", *data)
    f3 = b"\x1a" + _encode_varint(len(vec_bytes)) + vec_bytes
    return f1 + f2 + f3


def decode_protobuf_wire(buf: bytes) -> tuple[str, list[int], list[float]]:
    pos = 0
    model_id = ""
    shape: list[int] = []
    data: list[float] = []
    n = len(buf)
    while pos < n:
        tag = buf[pos]
        pos += 1
        length, pos = _decode_varint(buf, pos)
        chunk = buf[pos : pos + length]
        pos += length
        if tag == 0x0A:
            model_id = chunk.decode("utf-8")
        elif tag == 0x12:
            s_pos = 0
            while s_pos < len(chunk):
                d, s_pos = _decode_varint(chunk, s_pos)
                shape.append(d)
        elif tag == 0x1A:
            count = len(chunk) // 4
            data = list(struct.unpack(f"<{count}f", chunk))
    return model_id, shape, data


def run_comparison(*, dim: int = 768, count: int = 300) -> dict[str, Any]:
    vec = [round((i * 0.001234567) % 1.0, 7) for i in range(dim)]
    shape = [1, dim]
    model_id = "model-a-embed"
    clock = {"node-a": 1}

    # 1. VW01
    t0 = time.perf_counter()
    vw01_bytes = 0
    for _ in range(count):
        frame = vw01_client.encode_vw01(shape, vec, model_id, clock)
        vw01_bytes = len(frame)
        # Decode header + payload
        hdr_len = struct.unpack("<I", frame[4:8])[0]
        _ = json.loads(frame[8 : 8 + hdr_len].decode("utf-8"))
        _ = struct.unpack(f"<{dim}f", frame[8 + hdr_len :])
    vw01_s = max(1e-9, time.perf_counter() - t0)

    # 2. Protobuf wire format (packed float32, no vector clock)
    t0 = time.perf_counter()
    pb_bytes = 0
    for _ in range(count):
        raw = encode_protobuf_wire(shape, vec, model_id)
        pb_bytes = len(raw)
        _ = decode_protobuf_wire(raw)
    pb_s = max(1e-9, time.perf_counter() - t0)

    # 3. JSON
    t0 = time.perf_counter()
    json_bytes = 0
    for _ in range(count):
        txt = json.dumps({"model_id": model_id, "shape": shape, "vector_clock": clock, "data": vec}).encode("utf-8")
        json_bytes = len(txt)
        _ = json.loads(txt.decode("utf-8"))
    json_s = max(1e-9, time.perf_counter() - t0)

    return {
        "dim": dim,
        "count": count,
        "protocols": [
            {
                "name": "VW01 (vecwarp)",
                "wire_bytes": vw01_bytes,
                "frames_per_sec": round(count / vw01_s, 1),
                "us_per_frame": round((vw01_s * 1_000_000) / count, 1),
                "features": "Vector clock + model_id provenance + zero codegen",
            },
            {
                "name": "Protobuf Wire (packed f32)",
                "wire_bytes": pb_bytes,
                "frames_per_sec": round(count / pb_s, 1),
                "us_per_frame": round((pb_s * 1_000_000) / count, 1),
                "features": "Requires .proto schema; no built-in causal clock",
            },
            {
                "name": "JSON (UTF-8 text)",
                "wire_bytes": json_bytes,
                "frames_per_sec": round(count / json_s, 1),
                "us_per_frame": round((json_s * 1_000_000) / count, 1),
                "features": "Human-readable; heavy text parse overhead",
            },
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare VW01 vs Protobuf-wire vs JSON.")
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--json", action="store_true", help="Print raw JSON output")
    args = parser.parse_args()

    res = run_comparison(dim=args.dim, count=args.count)
    if args.json:
        print(json.dumps(res, indent=2))
        return

    print(f"| Protocol | Wire Bytes (dim={res['dim']}) | Throughput (frames/s) | Latency (us/frame) | Notes |")
    print("|---|---:|---:|---:|---|")
    for p in res["protocols"]:
        print(f"| {p['name']} | {p['wire_bytes']} | {p['frames_per_sec']} | {p['us_per_frame']} | {p['features']} |")


if __name__ == "__main__":
    main()
