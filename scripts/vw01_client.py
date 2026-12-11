"""Independent Python VW01 wire-protocol encoder/decoder for cross-language interoperability."""

from __future__ import annotations

import json
import socket
import struct
from typing import Any

MAGIC = b"VW01"


def encode_vw01(shape: list[int], data: list[float], model_id: str, vector_clock: dict[str, int], adapter_id: str | None = None) -> bytes:
    header = {
        "shape": shape,
        "dtype": "f32",
        "model_id": model_id,
        "adapter_id": adapter_id,
        "vector_clock": vector_clock,
    }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    payload = struct.pack(f"<{len(data)}f", *data)
    return MAGIC + struct.pack("<I", len(hdr_bytes)) + hdr_bytes + payload


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("Unexpected EOF reading VW01 frame")
        buf.extend(chunk)
    return bytes(buf)


def read_vw01(sock: socket.socket) -> tuple[dict[str, Any], list[float]]:
    magic = _recv_exact(sock, 4)
    if magic != MAGIC:
        raise ValueError(f"Invalid VW01 magic: {magic!r}")
    (hdr_len,) = struct.unpack("<I", _recv_exact(sock, 4))
    header = json.loads(_recv_exact(sock, hdr_len).decode("utf-8"))
    elems = 1
    for d in header["shape"]:
        elems *= d
    raw = _recv_exact(sock, elems * 4)
    data = list(struct.unpack(f"<{elems}f", raw))
    return header, data
