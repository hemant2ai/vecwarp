"""Zero-dependency linear alignment adapter fitter (ridge regression) for vecwarp."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Sequence


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve A x = b via Gaussian elimination with partial pivoting."""
    n = len(a)
    aug = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        if abs(aug[col][col]) < 1e-12:
            raise ValueError("Singular matrix while solving ridge system; increase --ridge.")
        div = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= div
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0.0:
                for j in range(col, n + 1):
                    aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _cosine(u: Sequence[float], v: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(u, v))
    nu = math.sqrt(sum(a * a for a in u))
    nv = math.sqrt(sum(b * b for b in v))
    if nu < 1e-12 or nv < 1e-12:
        return 0.0
    return dot / (nu * nv)


def fit_ridge_adapter(
    src_vecs: list[list[float]],
    dst_vecs: list[list[float]],
    *,
    src_model_id: str,
    dst_model_id: str,
    ridge: float = 1e-2,
    val_fraction: float = 0.2,
) -> dict:
    if len(src_vecs) != len(dst_vecs) or len(src_vecs) < 4:
        raise ValueError("Need at least 4 paired anchor embeddings of equal length.")
    in_dim = len(src_vecs[0])
    out_dim = len(dst_vecs[0])
    split = max(2, int(len(src_vecs) * (1.0 - val_fraction)))
    x_tr, y_tr = src_vecs[:split], dst_vecs[:split]
    x_va, y_va = src_vecs[split:], dst_vecs[split:]

    # Build X^T X + ridge * I (in_dim x in_dim)
    xtx = [[0.0] * in_dim for _ in range(in_dim)]
    for x in x_tr:
        for i in range(in_dim):
            xi = x[i]
            for j in range(in_dim):
                xtx[i][j] += xi * x[j]
    for i in range(in_dim):
        xtx[i][i] += ridge

    # Solve per output dimension -> row-major weights [out_dim * in_dim]
    weights: list[float] = []
    for k in range(out_dim):
        rhs = [sum(x_tr[n][i] * y_tr[n][k] for n in range(len(x_tr))) for i in range(in_dim)]
        w_row = _solve_linear_system(xtx, rhs)
        weights.extend(round(v, 7) for v in w_row)

    def predict(x: Sequence[float]) -> list[float]:
        return [sum(weights[r * in_dim + c] * x[c] for c in range(in_dim)) for r in range(out_dim)]

    eval_x = x_va if x_va else x_tr
    eval_y = y_va if y_va else y_tr
    cosines = [_cosine(predict(x), y) for x, y in zip(eval_x, eval_y)]
    mean_cos = round(sum(cosines) / len(cosines), 6)

    return {
        "adapter_version": 1,
        "src_model_id": src_model_id,
        "dst_model_id": dst_model_id,
        "in_dim": in_dim,
        "out_dim": out_dim,
        "heldout_cosine": mean_cos,
        "weights": weights,
        "bias": [0.0] * out_dim,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit a linear alignment adapter for vecwarp from paired embeddings.")
    parser.add_argument("--pairs", type=Path, required=True, help="JSON with {'src': [[...]], 'dst': [[...]]}")
    parser.add_argument("--out", type=Path, required=True, help="Output adapter JSON path")
    parser.add_argument("--src-model", default="model-a-embed")
    parser.add_argument("--dst-model", default="model-b-proj")
    parser.add_argument("--ridge", type=float, default=1e-2)
    args = parser.parse_args()

    data = json.loads(args.pairs.read_text(encoding="utf-8"))
    adapter = fit_ridge_adapter(
        data["src"],
        data["dst"],
        src_model_id=args.src_model,
        dst_model_id=args.dst_model,
        ridge=args.ridge,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(adapter, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} (heldout_cosine={adapter['heldout_cosine']})")


if __name__ == "__main__":
    main()
