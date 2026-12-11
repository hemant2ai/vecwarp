"""Benchmarking and regression-boundary harness for vecwarp."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import otel


def read_rss_kb(pid: int) -> int | None:
    status_file = Path(f"/proc/{pid}/status")
    if not status_file.exists():
        return None
    for line in status_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("VmRSS:") or line.startswith("VmHWM:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1])
    return None


def run_benchmark(
    bin_path: str,
    *,
    addr: str = "127.0.0.1:19091",
    dim: int = 768,
    out_dim: int = 384,
    count: int = 200,
    max_p95_us: int = 10_000,
) -> dict:
    consumer = subprocess.Popen(
        [bin_path, "consumer", "--listen", addr, "--in-dim", str(dim), "--out-dim", str(out_dim)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        time.sleep(0.4)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [bin_path, "bench", "--addr", addr, "--dim", str(dim), "--count", str(count)],
            text=True,
            capture_output=True,
            check=True,
        )
        wall_s = max(1e-6, time.perf_counter() - t0)
        stats = json.loads(proc.stdout.strip())
        stats["throughput_tensors_per_sec"] = round(count / wall_s, 1)
        stats["consumer_rss_kb"] = read_rss_kb(consumer.pid)
        stats["wire_ratio_vs_json"] = round(stats["vw01_wire_bytes"] / max(1, stats["json_equiv_bytes"]), 3)

        ok = stats["vw01_wire_bytes"] < stats["json_equiv_bytes"] * 0.65 and stats["p95_us"] <= max_p95_us
        otel.emit_span(
            "vecwarp",
            "vecwarp.bench",
            {
                "count": count,
                "dim": dim,
                "p50_us": stats["p50_us"],
                "p95_us": stats["p95_us"],
                "throughput_tensors_per_sec": stats["throughput_tensors_per_sec"],
                "wire_ratio_vs_json": stats["wire_ratio_vs_json"],
            },
            ok=ok,
            duration_ns=int(wall_s * 1_000_000_000),
        )

        if stats["vw01_wire_bytes"] >= stats["json_equiv_bytes"] * 0.65:
            raise AssertionError(f"Wire efficiency regression: {stats}")
        if stats["p95_us"] > max_p95_us:
            raise AssertionError(f"p95 latency regression ({stats['p95_us']}us > {max_p95_us}us): {stats}")
        return stats
    finally:
        consumer.terminate()
        consumer.wait(timeout=3)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run vecwarp latency, throughput, and RSS regression benchmark.")
    parser.add_argument("--bin", default=os.environ.get("VECWARP_BIN", "./target/release/vecwarp"))
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--dim", type=int, default=768)
    args = parser.parse_args()
    report = run_benchmark(args.bin, count=args.count, dim=args.dim)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
