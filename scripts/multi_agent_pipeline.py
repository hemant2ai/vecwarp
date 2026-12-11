"""Three-role multi-agent governance pipeline for vecwarp (Generator -> Tester -> Validator)."""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import fit_adapter  # noqa: E402
import otel  # noqa: E402
import vw01_client  # noqa: E402


def run_generator(*, simulate_regression: bool = False) -> dict:
    t0 = time.perf_counter_ns()
    rng = random.Random(42)
    true_w = [[rng.uniform(-1.0, 1.0) for _ in range(6)] for _ in range(3)]
    src = [[rng.uniform(-1.0, 1.0) for _ in range(6)] for _ in range(30)]
    dst = [[sum(true_w[r][c] * x[c] for c in range(6)) for r in range(3)] for x in src]

    adapter = fit_adapter.fit_ridge_adapter(
        src, dst, src_model_id="model-a-embed", dst_model_id="model-b-proj", ridge=1e-4
    )
    vec = [round((i * 0.001234567) % 1.0, 7) for i in range(768)]
    vw01_frame = vw01_client.encode_vw01([1, 768], vec, "model-a-embed", {"generator": 1})
    json_equiv = json.dumps({"model": "model-a-embed", "shape": [1, 768], "data": vec}).encode("utf-8")

    heldout = 0.42 if simulate_regression else adapter["heldout_cosine"]
    result = {
        "heldout_cosine": heldout,
        "vw01_bytes": len(vw01_frame),
        "json_bytes": len(json_equiv),
        "wire_ratio": round(len(vw01_frame) / max(1, len(json_equiv)), 3),
    }
    otel.emit_span(
        "vecwarp",
        "agent.task",
        {"step": "task", "role": "generator", "repo": "vecwarp", **result},
        ok=True,
        duration_ns=max(1, time.perf_counter_ns() - t0),
    )
    return result


def run_tester() -> bool:
    t0 = time.perf_counter_ns()
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", str(ROOT / "tests"), "-v"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    ok = proc.returncode == 0
    otel.emit_span(
        "vecwarp",
        "agent.test",
        {"step": "task", "role": "tester", "repo": "vecwarp", "exit_code": proc.returncode},
        ok=ok,
        duration_ns=max(1, time.perf_counter_ns() - t0),
    )
    if not ok:
        print(proc.stdout)
        print(proc.stderr)
    return ok


def run_validator(gen: dict, tests_ok: bool) -> bool:
    t0 = time.perf_counter_ns()
    sla_ok = tests_ok and gen["heldout_cosine"] >= 0.99 and gen["wire_ratio"] < 0.65
    otel.emit_span(
        "vecwarp",
        "agent.verify",
        {
            "step": "verify",
            "role": "validator",
            "repo": "vecwarp",
            "heldout_cosine": gen["heldout_cosine"],
            "wire_ratio": gen["wire_ratio"],
            "tests_ok": tests_ok,
        },
        ok=sla_ok,
        duration_ns=max(1, time.perf_counter_ns() - t0),
    )
    if not sla_ok:
        otel.emit_span(
            "governed-ci",
            "agent.remediate",
            {
                "step": "remediate",
                "role": "governor",
                "repo": "vecwarp",
                "action": "dry_run_rollback",
                "reason": f"SLA failed (cosine={gen['heldout_cosine']}, wire_ratio={gen['wire_ratio']})",
            },
            ok=True,
            duration_ns=2_000_000,
        )
    return sla_ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Run vecwarp 3-role multi-agent governance pipeline.")
    parser.add_argument("--simulate-regression", action="store_true", help="Trigger Validator failure + Remediation span")
    args = parser.parse_args()

    if not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") and not os.environ.get("OTEL_LOCAL_LOG"):
        os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] = "http://localhost:4318"

    gen = run_generator(simulate_regression=args.simulate_regression)
    tests_ok = run_tester()
    sla_ok = run_validator(gen, tests_ok)
    print(json.dumps({"generator": gen, "tests_ok": tests_ok, "sla_ok": sla_ok}, indent=2))
    if not sla_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
