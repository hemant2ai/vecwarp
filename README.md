# vecwarp — Binary Tensor-Streaming Protocol (`VW01`) in Rust

[![CI](https://github.com/hemant2ai/vecwarp/actions/workflows/ci.yml/badge.svg)](https://github.com/hemant2ai/vecwarp/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**`vecwarp` (`hemant2ai/vecwarp`) is a binary tensor-streaming wire protocol (`VW01`) and linear projection node in Rust with Lamport vector clocks and cross-language Python/Rust interoperability.**

---

## Name Disambiguation
`hemant2ai/vecwarp` is **not**:
- **AFNI `Vecwarp`** (a 3-vector spatial transformation tool for brain imaging)
- **`WarpSearch`** (a vector search benchmark engine)
- **`WARP`** (SIGIR 2025 multi-vector retrieval engine)

---

## Architecture & Semantic Drift Prevention

```mermaid
flowchart LR
  A["Node A (Producer)\nmodel-a-embed"] -->|"VW01 Binary Frame\n(shape + vector_clock + raw f32)"| B["Provenance & Bounds Gate\nsrc_model_id == header.model_id"]
  B -->|"Mismatch"| E["Fail-Closed Reject"]
  B -->|"Verified"| C["ProjectionAdapter\n(W*x + b, L2-norm)"]
  C -->|"VW01 Projected Tensor\n+ adapter_id"| D["Node B (Consumer)\nmodel-b-proj"]
```

### How `vecwarp` Prevents Semantic Drift
1. **Fail-Closed Provenance Locking (`src_model_id`):** When loaded with `--adapter adapter.json`, `vecwarp consumer` rejects any incoming `VW01` frame whose `header.model_id` does not match `adapter.src_model_id`, preventing silent cross-model misalignment.
2. **Held-Out Cosine Gate (`scripts/fit_adapter.py`):** Fits ridge-regression weights `(W, bias)` on paired anchor embeddings and reports `heldout_cosine` before deployment.
3. **Stamped Response Provenance:** Outgoing frames include `adapter_id` (`src_model_id->dst_model_id`) and updated `vector_clock`.
*(Without `--adapter`, `ProjectionAdapter::deterministic` is a synthetic transport/dimension benchmark only.)*

---

## Wire Format (`VW01`)

```text
+--------+------------+------------------------+-----------------------------------+
| "VW01" | u32 LE len | JSON metadata header   | Raw IEEE-754 LE f32 tensor bytes  |
| 4 B    | 4 B        | shape, dtype, clock    | product(shape) * 4 bytes          |
+--------+------------+------------------------+-----------------------------------+
```

- **Fail-Closed Framing:** Rejects bad magic, oversized headers (`> 16 KiB`), oversized payloads (`> 64 MiB`), and shape/element-count mismatches (`src/frame.rs`).
- **Cross-Language Reference:** Verified between Rust (`src/frame.rs`) and an independent Python `VW01` codec ([`scripts/vw01_client.py`](scripts/vw01_client.py)) in CI.
- **Causal Ordering:** Merges and increments per-node `vector_clock` counters on each hop.
- **Peer Config:** Reference topology in [`config/peers.json`](config/peers.json).

---

## Quick Start

### End-to-End Two-Node Rust Example
```bash
cargo run --example two_node_stream
```

### Benchmark & Regression Harness (`scripts/bench_harness.py`)
Measures `p50_us`, `p95_us`, `throughput_tensors_per_sec`, `consumer_rss_kb`, and `wire_ratio_vs_json` (`VW01` vs JSON), failing on regressions:
```bash
cargo build --release
python scripts/bench_harness.py --bin ./target/release/vecwarp --count 200 --dim 768
```

```bash
# Terminal 1: start consumer node (with --adapter adapter.json or synthetic --in-dim/--out-dim)
./target/release/vecwarp consumer --listen 127.0.0.1:9090 --in-dim 768 --out-dim 384

# Terminal 2: stream 100 raw f32 tensors and measure latency + VW01 wire bytes
./target/release/vecwarp bench --addr 127.0.0.1:9090 --dim 768 --count 100
```

### Fit a Linear Projection Adapter (`scripts/fit_adapter.py`) & Semantic Retrieval Demo
```bash
python scripts/fit_adapter.py --pairs pairs.json --out adapter.json --src-model model-a-embed --dst-model model-b-proj
python scripts/semantic_alignment_demo.py
```
`semantic_alignment_demo.py` streams 64-D Model A queries over `VW01` into a 32-D Model B index, lifting held-out Top-1 retrieval accuracy from **0.0%** (unaligned) to **100.0%** (`1.0`) with zero text decoding. When `--adapter adapter.json` is loaded, `vecwarp consumer` fails closed if an incoming tensor's `model_id` does not match `src_model_id`.

### Protocol Comparison (`scripts/compare_protocols.py`)
Measured in Python (`dim=768`, `count=300`):
```bash
python scripts/compare_protocols.py --dim 768 --count 300
```

| Protocol | Wire Bytes (`dim=768`) | Throughput (frames/s) | Latency (us/frame) | Notes |
|---|---:|---:|---:|---|
| `VW01` (`vecwarp`) | `3184` | `13944.3` | `71.7` | Vector clock + `model_id` provenance + zero codegen |
| Protobuf Wire (packed `f32`) | `3095` | `11446.5` | `87.4` | Requires `.proto` schema; no built-in causal clock |
| JSON (UTF-8 text) | `8446` | `1100.2` | `909.0` | Human-readable; heavy text parse overhead |

### Docker
```bash
docker build -t vecwarp .
docker run -p 9090:9090 vecwarp
```

---

## Threat Model & Deployment Topology
- **Network Trust Assumption:** `v0.1` has no built-in TLS, authentication, or frame MACs. On an untrusted network, an attacker can **read raw tensors**, **inject frames**, or **replay vector clocks**.
- **Recommended Deployment:** Run on `127.0.0.1` (localhost) or behind a **WireGuard / mTLS sidecar** in production VPCs.

## Known Limits & Benchmark Scope
- **Protocol benchmark scope:** `scripts/compare_protocols.py` benchmarks `VW01` against Protobuf-style packed `f32` wire encoding and JSON. Benchmarking `VW01` against **Apache Arrow Flight** and **FlatBuffers** over TCP/IPC on identical hardware remains future work.
- **Transport benchmark vs. semantic alignment:** Without `--adapter`, `ProjectionAdapter::deterministic` is a synthetic linear dimension projection for transport benchmarking—not a trained semantic alignment layer.

## Run Tests
```bash
cargo test
cargo build --release
VECWARP_BIN=./target/release/vecwarp python -m unittest discover -s tests -v
```

## License
[Apache-2.0](LICENSE)
