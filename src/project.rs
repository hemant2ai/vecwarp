use serde::Deserialize;
use std::fs;
use std::path::Path;

pub const ADAPTER_VERSION: u32 = 1;

#[derive(Debug, Deserialize)]
pub struct AdapterFile {
    pub adapter_version: u32,
    pub src_model_id: String,
    pub dst_model_id: String,
    pub in_dim: usize,
    pub out_dim: usize,
    pub weights: Vec<f32>,
    #[serde(default)]
    pub bias: Vec<f32>,
}

/// Linear dimension projection / alignment adapter (R^in_dim -> R^out_dim).
pub struct ProjectionAdapter {
    pub in_dim: usize,
    pub out_dim: usize,
    pub src_model_id: Option<String>,
    pub dst_model_id: Option<String>,
    pub adapter_id: Option<String>,
    weights: Vec<f32>, // row-major [out_dim * in_dim]
    bias: Vec<f32>,
}

impl ProjectionAdapter {
    pub fn deterministic(in_dim: usize, out_dim: usize) -> Self {
        let scale = 1.0 / (in_dim.max(1) as f32).sqrt();
        let mut weights = Vec::with_capacity(out_dim * in_dim);
        for row in 0..out_dim {
            for col in 0..in_dim {
                let idx = ((row * 131 + col * 17) % 97) as f32 / 97.0 - 0.5;
                weights.push(idx * scale);
            }
        }
        Self {
            in_dim,
            out_dim,
            src_model_id: None,
            dst_model_id: None,
            adapter_id: Some("synthetic-deterministic".to_string()),
            weights,
            bias: vec![0.0; out_dim],
        }
    }

    pub fn with_src_model_id(mut self, src: &str) -> Self {
        self.src_model_id = Some(src.to_string());
        self
    }

    pub fn from_file(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path).map_err(|e| format!("Failed reading adapter: {e}"))?;
        let af: AdapterFile =
            serde_json::from_str(&raw).map_err(|e| format!("Invalid adapter JSON: {e}"))?;
        if af.adapter_version != ADAPTER_VERSION {
            return Err(format!("Unsupported adapter_version: {}", af.adapter_version));
        }
        if af.weights.len() != af.out_dim * af.in_dim {
            return Err(format!(
                "Expected {} weights ({}x{}), got {}",
                af.out_dim * af.in_dim,
                af.out_dim,
                af.in_dim,
                af.weights.len()
            ));
        }
        let bias = if af.bias.is_empty() {
            vec![0.0; af.out_dim]
        } else if af.bias.len() == af.out_dim {
            af.bias
        } else {
            return Err(format!("Expected {} bias entries, got {}", af.out_dim, af.bias.len()));
        };
        let aid = format!("{}->{}", af.src_model_id, af.dst_model_id);
        Ok(Self {
            in_dim: af.in_dim,
            out_dim: af.out_dim,
            src_model_id: Some(af.src_model_id),
            dst_model_id: Some(af.dst_model_id),
            adapter_id: Some(aid),
            weights: af.weights,
            bias,
        })
    }

    pub fn project_l2(&self, input: &[f32], incoming_model_id: &str) -> Result<Vec<f32>, String> {
        if let Some(ref expected) = self.src_model_id {
            if incoming_model_id != expected {
                return Err(format!(
                    "Model provenance mismatch: expected '{expected}', got '{incoming_model_id}'"
                ));
            }
        }
        if input.len() != self.in_dim {
            return Err(format!(
                "Input dimension mismatch: expected {}, got {}",
                self.in_dim,
                input.len()
            ));
        }
        let mut out = vec![0.0f32; self.out_dim];
        for row in 0..self.out_dim {
            let base = row * self.in_dim;
            let mut acc = self.bias[row];
            for col in 0..self.in_dim {
                acc += self.weights[base + col] * input[col];
            }
            out[row] = acc;
        }
        let norm: f32 = out.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 1e-12 {
            for v in &mut out {
                *v /= norm;
            }
        }
        Ok(out)
    }
}
