import json
import os
import subprocess
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VECWARP_BIN = os.environ.get("VECWARP_BIN")


class TestVecwarpProtocol(unittest.TestCase):
    def test_peers_config_present(self) -> None:
        cfg = json.loads((ROOT / "config" / "peers.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["wire_protocol"], "VW01")
        self.assertEqual(len(cfg["nodes"]), 2)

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
        finally:
            consumer.terminate()
            consumer.wait(timeout=3)


if __name__ == "__main__":
    unittest.main()
