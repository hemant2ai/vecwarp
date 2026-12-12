import json
import os
import random
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import fit_adapter  # noqa: E402
import bench_harness  # noqa: E402
import compare_protocols  # noqa: E402
import otel  # noqa: E402
import semantic_alignment_demo  # noqa: E402
import vw01_client  # noqa: E402

VECWARP_BIN = os.environ.get("VECWARP_BIN")


class TestVecwarpProtocol(unittest.TestCase):
    def test_peers_config_and_ridge_adapter_fitter(self) -> None:
        cfg = json.loads((ROOT / "config" / "peers.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["wire_protocol"], "VW01")
        self.assertEqual(len(cfg["nodes"]), 2)

        # Fit linear alignment adapter from paired 6-D -> 3-D embeddings
        rng = random.Random(42)
        true_w = [[rng.uniform(-1.0, 1.0) for _ in range(6)] for _ in range(3)]
        src = [[rng.uniform(-1.0, 1.0) for _ in range(6)] for _ in range(30)]
        dst = [[sum(true_w[r][c] * x[c] for c in range(6)) for r in range(3)] for x in src]

        adapter = fit_adapter.fit_ridge_adapter(
            src, dst, src_model_id="model-a-embed", dst_model_id="model-b-proj", ridge=1e-4
        )
        self.assertEqual(adapter["adapter_version"], 1)
        self.assertGreater(adapter["heldout_cosine"], 0.999)

        with tempfile.TemporaryDirectory() as tmp:
            pairs_path = Path(tmp) / "pairs.json"
            out_path = Path(tmp) / "adapter.json"
            pairs_path.write_text(json.dumps({"src": src, "dst": dst}), encoding="utf-8")
            subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "fit_adapter.py"), "--pairs", str(pairs_path), "--out", str(out_path)],
                check=True,
                capture_output=True,
            )
            self.assertTrue(out_path.exists())

            # Verify OTLP JSON span emission via OTEL_LOCAL_LOG
            otel_path = Path(tmp) / "otel.jsonl"
            prev = os.environ.get("OTEL_LOCAL_LOG")
            os.environ["OTEL_LOCAL_LOG"] = str(otel_path)
            try:
                self.assertTrue(otel.emit_span("vecwarp", "vecwarp.unit", {"heldout_cosine": adapter["heldout_cosine"]}))
            finally:
                if prev is None:
                    os.environ.pop("OTEL_LOCAL_LOG", None)
                else:
                    os.environ["OTEL_LOCAL_LOG"] = prev
            span_doc = json.loads(otel_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(span_doc["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["name"], "vecwarp.unit")

    @unittest.skipUnless(VECWARP_BIN, "Set VECWARP_BIN to run live TCP binary tensor streaming tests")
    def test_live_tcp_tensor_projection_and_wire_savings(self) -> None:
        consumer = subprocess.Popen(
            [VECWARP_BIN, "consumer", "--listen", "127.0.0.1:19090", "--in-dim", "768", "--out-dim", "384"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            time.sleep(0.4)
            bench = subprocess.run(
                [VECWARP_BIN, "bench", "--addr", "127.0.0.1:19090", "--dim", "768", "--count", "50"],
                text=True,
                capture_output=True,
                check=True,
            )
            stats = json.loads(bench.stdout.strip())
            self.assertEqual(stats["count"], 50)
            self.assertEqual(stats["out_shape"], [1, 384])
            # Raw little-endian f32 frame must be substantially smaller than JSON float array
            self.assertLess(stats["vw01_wire_bytes"], stats["json_equiv_bytes"])

            # Cross-language interop: independent Python VW01 client talking to Rust consumer
            with socket.create_connection(("127.0.0.1", 19090), timeout=3) as sock:
                frame = vw01_client.encode_vw01([1, 768], [0.1] * 768, "model-a-embed", {"py-client": 1})
                sock.sendall(frame)
                hdr, vec = vw01_client.read_vw01(sock)
                self.assertEqual(hdr["shape"], [1, 384])
                self.assertEqual(len(vec), 384)
                self.assertEqual(hdr["vector_clock"]["py-client"], 1)
        finally:
            consumer.terminate()
            consumer.wait(timeout=3)

        # Run full regression-boundary benchmark harness (latency, throughput, RSS, wire ratio)
        report = bench_harness.run_benchmark(VECWARP_BIN, addr="127.0.0.1:19092", count=100)
        self.assertGreater(report["throughput_tensors_per_sec"], 100.0)
        self.assertLess(report["wire_ratio_vs_json"], 0.65)

    def test_protocol_comparison_and_semantic_retrieval(self) -> None:
        cmp = compare_protocols.run_comparison(dim=128, count=50)
        by_name = {p["name"]: p for p in cmp["protocols"]}
        self.assertLess(by_name["VW01 (vecwarp)"]["wire_bytes"], by_name["JSON (UTF-8 text)"]["wire_bytes"])

        demo = semantic_alignment_demo.run_demo(src_dim=64, dst_dim=32, anchors=32, queries=12)
        self.assertGreater(demo["aligned_vw01_top1_acc"], demo["unaligned_top1_acc"])
        self.assertGreaterEqual(demo["aligned_vw01_top1_acc"], 0.9)


if __name__ == "__main__":
    unittest.main()
