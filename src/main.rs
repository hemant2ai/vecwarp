use vecwarp::frame::{merge_and_tick_clock, TensorFrame, TensorHeader};
use vecwarp::project::ProjectionAdapter;
use serde_json::json;
use std::collections::BTreeMap;
use std::env;
use std::io::{BufReader, BufWriter};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::thread;
use std::time::Instant;

fn handle_peer(
    stream: TcpStream,
    adapter: &ProjectionAdapter,
    node_id: &str,
    default_model_id: &str,
) {
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });
    let mut writer = BufWriter::new(stream);
    let mut local_clock: BTreeMap<String, u64> = BTreeMap::new();

    while let Ok(req) = TensorFrame::read_from(&mut reader) {
        merge_and_tick_clock(&mut local_clock, &req.header.vector_clock, node_id);
        let projected = match adapter.project_l2(&req.data, &req.header.model_id) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[{node_id}] projection error: {e}");
                break;
            }
        };
        let out_model = adapter
            .dst_model_id
            .clone()
            .unwrap_or_else(|| default_model_id.to_string());
        let resp = TensorFrame {
            header: TensorHeader {
                shape: vec![1, projected.len()],
                dtype: "f32".to_string(),
                model_id: out_model,
                adapter_id: adapter.adapter_id.clone(),
                vector_clock: local_clock.clone(),
            },
            data: projected,
        };
        if resp.write_to(&mut writer).is_err() {
            break;
        }
    }
}

fn run_consumer(listen: &str, adapter: ProjectionAdapter, node_id: &str, model_id: &str) {
    let listener = TcpListener::bind(listen).unwrap_or_else(|e| {
        eprintln!("Failed to bind {listen}: {e}");
        std::process::exit(1);
    });
    eprintln!(
        "vecwarp consumer listening on {listen} (R^{} -> R^{}, adapter={:?})",
        adapter.in_dim, adapter.out_dim, adapter.adapter_id
    );
    let adapter = std::sync::Arc::new(adapter);
    for stream in listener.incoming().flatten() {
        let ad = std::sync::Arc::clone(&adapter);
        let nid = node_id.to_string();
        let mid = model_id.to_string();
        thread::spawn(move || handle_peer(stream, &ad, &nid, &mid));
    }
}

fn run_bench(addr: &str, dim: usize, count: usize) {
    let stream = TcpStream::connect(addr).unwrap_or_else(|e| {
        eprintln!("Failed to connect {addr}: {e}");
        std::process::exit(1);
    });
    let mut writer = BufWriter::new(stream.try_clone().expect("clone"));
    let mut reader = BufReader::new(stream);

    let sample: Vec<f32> = (0..dim).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
    let json_bytes = serde_json::to_vec(&json!({
        "shape": [1, dim],
        "dtype": "f32",
        "model_id": "model-a",
        "data": sample
    }))
    .unwrap()
    .len();

    let mut clock = BTreeMap::new();
    let mut latencies_us = Vec::with_capacity(count);
    let mut wire_bytes = 0usize;
    let mut last_out_shape = Vec::new();

    for i in 0..count {
        clock.insert("producer".to_string(), (i + 1) as u64);
        let frame = TensorFrame {
            header: TensorHeader {
                shape: vec![1, dim],
                dtype: "f32".to_string(),
                model_id: "model-a-embed".to_string(),
                adapter_id: None,
                vector_clock: clock.clone(),
            },
            data: sample.clone(),
        };
        if i == 0 {
            let mut probe = Vec::new();
            frame.write_to(&mut probe).unwrap();
            wire_bytes = probe.len();
        }
        let t0 = Instant::now();
        frame.write_to(&mut writer).expect("write frame");
        let resp = TensorFrame::read_from(&mut reader).expect("read projected frame");
        latencies_us.push(t0.elapsed().as_micros());
        last_out_shape = resp.header.shape;
    }

    latencies_us.sort_unstable();
    let p50 = latencies_us[latencies_us.len() / 2];
    let p95 = latencies_us[(latencies_us.len() * 95) / 100];
    println!(
        "{}",
        json!({
            "count": count,
            "in_dim": dim,
            "out_shape": last_out_shape,
            "vw01_wire_bytes": wire_bytes,
            "json_equiv_bytes": json_bytes,
            "p50_us": p50,
            "p95_us": p95
        })
    );
}

fn flag_val(args: &[String], name: &str, default: &str) -> String {
    args.windows(2)
        .find(|w| w[0] == name)
        .map(|w| w[1].clone())
        .unwrap_or_else(|| default.to_string())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let sub = args.first().map(String::as_str).unwrap_or("");
    match sub {
        "consumer" => {
            let listen = flag_val(&args, "--listen", "127.0.0.1:9090");
            let node_id = flag_val(&args, "--node-id", "node-b");
            let model_id = flag_val(&args, "--model-id", "model-b-proj");
            let adapter_path = flag_val(&args, "--adapter", "");
            let adapter = if adapter_path.is_empty() {
                let in_dim: usize = flag_val(&args, "--in-dim", "768").parse().unwrap_or(768);
                let out_dim: usize = flag_val(&args, "--out-dim", "384").parse().unwrap_or(384);
                ProjectionAdapter::deterministic(in_dim, out_dim)
            } else {
                ProjectionAdapter::from_file(Path::new(&adapter_path)).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(2);
                })
            };
            run_consumer(&listen, adapter, &node_id, &model_id);
        }
        "bench" => {
            let addr = flag_val(&args, "--addr", "127.0.0.1:9090");
            let dim: usize = flag_val(&args, "--dim", "768").parse().unwrap_or(768);
            let count: usize = flag_val(&args, "--count", "100").parse().unwrap_or(100);
            run_bench(&addr, dim, count);
        }
        _ => {
            eprintln!("Usage:\n  vecwarp consumer --listen 127.0.0.1:9090 --in-dim 768 --out-dim 384\n  vecwarp bench --addr 127.0.0.1:9090 --dim 768 --count 100");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn binary_frame_roundtrip_clock_and_projection() {
        let mut clock = BTreeMap::new();
        clock.insert("node-a".to_string(), 3);
        let frame = TensorFrame {
            header: TensorHeader {
                shape: vec![1, 4],
                dtype: "f32".to_string(),
                model_id: "embed-a".to_string(),
                adapter_id: None,
                vector_clock: clock.clone(),
            },
            data: vec![0.1, -0.2, 0.3, 0.4],
        };
        let mut buf = Vec::new();
        frame.write_to(&mut buf).unwrap();
        let decoded = TensorFrame::read_from(&mut Cursor::new(&buf)).unwrap();
        assert_eq!(decoded.header, frame.header);
        assert_eq!(decoded.data, frame.data);

        // Corrupt magic must fail closed
        buf[0] = b'X';
        assert!(TensorFrame::read_from(&mut Cursor::new(&buf)).is_err());

        // Projection & vector clock merge
        let adapter = ProjectionAdapter::deterministic(4, 2);
        let out = adapter.project_l2(&frame.data, "embed-a").unwrap();
        assert_eq!(out.len(), 2);
        let norm: f32 = out.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4);

        // Provenance mismatch must fail closed when adapter specifies src_model_id
        let strict_adapter = adapter.with_src_model_id("model-a");
        assert!(strict_adapter.project_l2(&frame.data, "wrong-model").is_err());
        assert!(strict_adapter.project_l2(&frame.data, "model-a").is_ok());

        // Performance & wire-size regression boundary: 100 x 768-D -> 384-D frames
        let perf_adapter = ProjectionAdapter::deterministic(768, 384);
        let vec768: Vec<f32> = (0..768).map(|i| (i as f32) * 0.001).collect();
        let perf_frame = TensorFrame {
            header: TensorHeader {
                shape: vec![1, 768],
                dtype: "f32".to_string(),
                model_id: "embed-a".to_string(),
                adapter_id: None,
                vector_clock: clock.clone(),
            },
            data: vec768.clone(),
        };
        let t0 = Instant::now();
        let mut wire_len = 0usize;
        for _ in 0..100 {
            let mut b = Vec::with_capacity(4096);
            perf_frame.write_to(&mut b).unwrap();
            wire_len = b.len();
            let dec = TensorFrame::read_from(&mut Cursor::new(&b)).unwrap();
            let out = perf_adapter.project_l2(&dec.data, &dec.header.model_id).unwrap();
            assert_eq!(out.len(), 384);
        }
        let elapsed_ms = t0.elapsed().as_millis();
        let json_len = serde_json::to_vec(&json!({"shape": [1, 768], "data": vec768})).unwrap().len();
        assert!(wire_len * 100 < json_len * 55, "VW01 wire size regression: {wire_len} vs JSON {json_len}");
        assert!(elapsed_ms < 2000, "100-frame encode/decode/project exceeded 2000ms budget: {elapsed_ms}ms");

        let mut local = BTreeMap::new();
        merge_and_tick_clock(&mut local, &clock, "node-b");
        assert_eq!(local.get("node-a"), Some(&3));
        assert_eq!(local.get("node-b"), Some(&1));
    }
}
