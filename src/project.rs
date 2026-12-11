/// Deterministic linear dimension projection adapter (R^in_dim -> R^out_dim).
pub struct ProjectionAdapter {
    pub in_dim: usize,
    pub out_dim: usize,
    weights: Vec<f32>, // row-major [out_dim * in_dim]
}

impl ProjectionAdapter {
    pub fn deterministic(in_dim: usize, out_dim: usize) -> Self {
        let scale = 1.0 / (in_dim.max(1) as f32).sqrt();
        let mut weights = Vec::with_capacity(out_dim * in_dim);
        for row in 0..out_dim {
            for col in 0..in_dim {
                // Deterministic pseudo-random-like orthogonal-ish weights for repeatable PoC runs
                let idx = ((row * 131 + col * 17) % 97) as f32 / 97.0 - 0.5;
                weights.push(idx * scale);
            }
        }
        Self {
            in_dim,
            out_dim,
            weights,
        }
    }

    pub fn project_l2(&self, input: &[f32]) -> Result<Vec<f32>, String> {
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
            let mut acc = 0.0f32;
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
