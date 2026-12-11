# vecwarp — Binary Tensor-Streaming Wire Protocol in Rust

[![CI](https://github.com/hemant2ai/vecwarp/actions/workflows/ci.yml/badge.svg)](https://github.com/hemant2ai/vecwarp/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**`vecwarp` streams raw `f32` embedding tensors between producer and consumer nodes over TCP using a compact binary wire frame (`VW01`), Lamport vector clocks, and a linear dimension projection adapter (`R^d_in → R^d_out`)—skipping JSON/text serialization of float arrays.**

---

## Wire Format (`VW01`)

```text
+--------+------------+------------------------+-----------------------------------+
| "VW01" | u32 LE len | JSON metadata header   | Raw IEEE-754 LE f32 tensor bytes  |
| 4 B    | 4 B        | shape, dtype, clock    | product(shape) * 4 bytes          |
+--------+------------+------------------------+-----------------------------------+
```

- **Fail-Closed Framing:** Rejects bad magic, oversized headers (`> 16 KiB`), oversized payloads (`> 64 MiB`), and shape/element-count mismatches (`src/frame.rs`).
- **Causal Ordering:** Merges and increments per-node `vector_clock` counters on each hop.
- **Peer Config:** Reference topology in [`config/peers.json`](config/peers.json).

---

## Quick Start

```bash
cargo build --release

# Terminal 1: start consumer node with a trained alignment adapter (or synthetic --in-dim/--out-dim)
./target/release/vecwarp consumer --listen 127.0.0.1:9090 --adapter adapter.json

# Terminal 2: stream 100 raw f32 tensors and compare VW01 bytes vs JSON float array
./target/release/vecwarp bench --addr 127.0.0.1:9090 --dim 768 --count 100
```

### Fit a Linear Alignment Adapter (`scripts/fit_adapter.py`)
Train a ridge-regression projection matrix from paired anchor embeddings (`Model A` → `Model B`) and measure held-out cosine similarity:
```bash
python scripts/fit_adapter.py --pairs pairs.json --out adapter.json --src-model model-a-embed --dst-model model-b-proj
```
When `--adapter adapter.json` is loaded, `vecwarp consumer` **fails closed** if an incoming tensor's `model_id` does not match `src_model_id`.

### Docker
```bash
docker build -t vecwarp .
docker run -p 9090:9090 vecwarp
```

---

## Known Limits & Scope
- **Systems PoC, not a trained semantic aligner:** `ProjectionAdapter` performs a deterministic linear dimension projection (`R^d_A → R^d_B`) for transport and latency benchmarking. Transferring meaning between two *different* foundation models requires training projection weights on aligned pairs.
- **No TLS or auth in v0.1:** Intended for localhost / trusted VPC benchmarking; wrap with mTLS/WireGuard for untrusted networks.

## Run Tests
```bash
cargo test
cargo build --release
VECWARP_BIN=./target/release/vecwarp python -m unittest discover -s tests -v
```

## License
[Apache-2.0](LICENSE)
