"""Cross-model semantic retrieval demo over VW01 binary frames (zero text decoding)."""

from __future__ import annotations

import argparse
import json
import math
import random
import struct
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fit_adapter  # noqa: E402
import vw01_client  # noqa: E402


def _norm(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _apply_adapter(adapter: dict[str, Any], x: list[float]) -> list[float]:
    weights = adapter["weights"]
    bias = adapter["bias"]
    in_dim = adapter["in_dim"]
    out_dim = adapter["out_dim"]
    out = [sum(weights[r * in_dim + c] * x[c] for c in range(in_dim)) + bias[r] for r in range(out_dim)]
    return _norm(out)


def run_demo(*, src_dim: int = 64, dst_dim: int = 32, anchors: int = 32, queries: int = 12) -> dict[str, Any]:
    rng = random.Random(2026)

    # Shared latent concept vectors (unit-normalized)
    total = anchors + queries
    concepts = [_norm([rng.gauss(0.0, 1.0) for _ in range(dst_dim)]) for _ in range(total)]

    # Model A embeds into src_dim via random projection A; Model B embeds into dst_dim via rotated basis B
    proj_a = [[rng.gauss(0.0, 1.0 / math.sqrt(src_dim)) for _ in range(dst_dim)] for _ in range(src_dim)]
    proj_b = [[rng.gauss(0.0, 1.0 / math.sqrt(dst_dim)) for _ in range(dst_dim)] for _ in range(dst_dim)]

    emb_a = [_norm([sum(row[j] * c[j] for j in range(dst_dim)) for row in proj_a]) for c in concepts]
    emb_b = [_norm([sum(row[j] * c[j] for j in range(dst_dim)) for row in proj_b]) for c in concepts]

    # Fit linear alignment adapter on anchor pairs only
    adapter = fit_adapter.fit_ridge_adapter(
        emb_a[:anchors],
        emb_b[:anchors],
        src_model_id="model-a-embed",
        dst_model_id="model-b-index",
        ridge=1e-3,
    )

    # Held-out query index in Model B
    index_b = emb_b[anchors:]
    unaligned_hits = 0
    aligned_hits = 0

    for idx in range(queries):
        q_a = emb_a[anchors + idx]
        # Baseline: naive truncation without alignment
        naive_q = _norm(q_a[:dst_dim])
        naive_best = max(range(queries), key=lambda k: _dot(naive_q, index_b[k]))
        if naive_best == idx:
            unaligned_hits += 1

        # VW01 wire round-trip + adapter projection
        frame = vw01_client.encode_vw01([1, src_dim], q_a, "model-a-embed", {"query": idx + 1})
        hdr_len = struct.unpack("<I", frame[4:8])[0]
        hdr = json.loads(frame[8 : 8 + hdr_len].decode("utf-8"))
        assert hdr["model_id"] == adapter["src_model_id"], "Provenance mismatch!"
        decoded_q = list(struct.unpack(f"<{src_dim}f", frame[8 + hdr_len :]))
        aligned_q = _apply_adapter(adapter, decoded_q)
        aligned_best = max(range(queries), key=lambda k: _dot(aligned_q, index_b[k]))
        if aligned_best == idx:
            aligned_hits += 1

    return {
        "anchors": anchors,
        "heldout_queries": queries,
        "heldout_cosine": adapter["heldout_cosine"],
        "unaligned_top1_acc": round(unaligned_hits / queries, 3),
        "aligned_vw01_top1_acc": round(aligned_hits / queries, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Demonstrate cross-model Top-1 retrieval over VW01.")
    parser.add_argument("--src-dim", type=int, default=64)
    parser.add_argument("--dst-dim", type=int, default=32)
    args = parser.parse_args()
    print(json.dumps(run_demo(src_dim=args.src_dim, dst_dim=args.dst_dim), indent=2))


if __name__ == "__main__":
    main()
