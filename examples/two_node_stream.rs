//! End-to-end two-node VW01 binary tensor streaming example (no text/JSON float decoding).
//! Run with: cargo run --example two_node_stream

use std::collections::BTreeMap;
use std::io::{BufReader, BufWriter};
use std::net::{TcpListener, TcpStream};
use std::thread;
use std::time::Instant;
use vecwarp::frame::{merge_and_tick_clock, TensorFrame, TensorHeader};
use vecwarp::project::ProjectionAdapter;

fn main() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let addr = listener.local_addr().unwrap();

    // Consumer node (Node B): expects model-a-embed tensors, projects 768-D -> 384-D
    let server = thread::spawn(move || {
        let (stream, _) = listener.accept().expect("accept");
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut writer = BufWriter::new(stream);
        let adapter = ProjectionAdapter::deterministic(768, 384).with_src_model_id("model-a-embed");
        let mut clock = BTreeMap::new();

        while let Ok(req) = TensorFrame::read_from(&mut reader) {
            merge_and_tick_clock(&mut clock, &req.header.vector_clock, "node-b");
            let projected = adapter
                .project_l2(&req.data, &req.header.model_id)
                .expect("provenance + dim check");
            let resp = TensorFrame {
                header: TensorHeader {
                    shape: vec![1, projected.len()],
                    dtype: "f32".to_string(),
                    model_id: "model-b-proj".to_string(),
                    adapter_id: adapter.adapter_id.clone(),
                    vector_clock: clock.clone(),
                },
                data: projected,
            };
            resp.write_to(&mut writer).expect("write response");
        }
    });

    // Producer node (Node A): streams 10 raw 768-D f32 tensors directly over TCP
    let stream = TcpStream::connect(addr).expect("connect consumer");
    let mut writer = BufWriter::new(stream.try_clone().unwrap());
    let mut reader = BufReader::new(stream);
    let mut clock = BTreeMap::new();
    let sample: Vec<f32> = (0..768).map(|i| (i as f32) * 0.001).collect();

    let t0 = Instant::now();
    for step in 1..=10u64 {
        clock.insert("node-a".to_string(), step);
        let req = TensorFrame {
            header: TensorHeader {
                shape: vec![1, 768],
                dtype: "f32".to_string(),
                model_id: "model-a-embed".to_string(),
                adapter_id: None,
                vector_clock: clock.clone(),
            },
            data: sample.clone(),
        };
        req.write_to(&mut writer).expect("write");
        let resp = TensorFrame::read_from(&mut reader).expect("read");
        assert_eq!(resp.header.shape, vec![1, 384]);
        clock = resp.header.vector_clock;
    }
    drop(writer);
    drop(reader);
    server.join().expect("join server");

    println!(
        "Streamed 10 x 768-D -> 384-D VW01 frames in {:?} (final clock: {:?})",
        t0.elapsed(),
        clock
    );
}
