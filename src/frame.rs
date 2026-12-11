use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{self, Read, Write};

pub const MAGIC: &[u8; 4] = b"VW01";
pub const MAX_HEADER_BYTES: usize = 16 * 1024;
pub const MAX_PAYLOAD_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TensorHeader {
    pub shape: Vec<usize>,
    pub dtype: String,
    pub model_id: String,
    #[serde(default)]
    pub adapter_id: Option<String>,
    pub vector_clock: BTreeMap<String, u64>,
}

#[derive(Debug, Clone)]
pub struct TensorFrame {
    pub header: TensorHeader,
    pub data: Vec<f32>,
}

impl TensorFrame {
    pub fn validate(&self) -> Result<(), String> {
        if self.header.dtype != "f32" {
            return Err(format!("Unsupported dtype '{}' (expected 'f32')", self.header.dtype));
        }
        let expected_elems: usize = self
            .header
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| "Shape overflow".to_string())?;
        if self.header.shape.is_empty() || expected_elems != self.data.len() {
            return Err(format!(
                "Shape {:?} expects {} elements, got {}",
                self.header.shape,
                expected_elems,
                self.data.len()
            ));
        }
        Ok(())
    }

    pub fn write_to<W: Write>(&self, writer: &mut W) -> io::Result<()> {
        self.validate()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let hdr_bytes = serde_json::to_vec(&self.header)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        if hdr_bytes.len() > MAX_HEADER_BYTES {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "Header too large"));
        }
        let payload_bytes = self.data.len() * 4;
        if payload_bytes > MAX_PAYLOAD_BYTES {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "Payload too large"));
        }

        writer.write_all(MAGIC)?;
        writer.write_all(&(hdr_bytes.len() as u32).to_le_bytes())?;
        writer.write_all(&hdr_bytes)?;
        let mut raw = Vec::with_capacity(payload_bytes);
        for &val in &self.data {
            raw.extend_from_slice(&val.to_le_bytes());
        }
        writer.write_all(&raw)?;
        writer.flush()
    }

    pub fn read_from<R: Read>(reader: &mut R) -> io::Result<Self> {
        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Invalid VW01 magic"));
        }
        let mut len_buf = [0u8; 4];
        reader.read_exact(&mut len_buf)?;
        let hdr_len = u32::from_le_bytes(len_buf) as usize;
        if hdr_len == 0 || hdr_len > MAX_HEADER_BYTES {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Invalid header length"));
        }
        let mut hdr_buf = vec![0u8; hdr_len];
        reader.read_exact(&mut hdr_buf)?;
        let header: TensorHeader = serde_json::from_slice(&hdr_buf)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        if header.dtype != "f32" || header.shape.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Invalid tensor metadata"));
        }
        let elems: usize = header
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Shape overflow"))?;
        let payload_bytes = elems
            .checked_mul(4)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Payload overflow"))?;
        if payload_bytes > MAX_PAYLOAD_BYTES {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Payload exceeds limit"));
        }

        let mut raw = vec![0u8; payload_bytes];
        reader.read_exact(&mut raw)?;
        let mut data = Vec::with_capacity(elems);
        for chunk in raw.chunks_exact(4) {
            data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        let frame = Self { header, data };
        frame
            .validate()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        Ok(frame)
    }
}

pub fn merge_and_tick_clock(
    local: &mut BTreeMap<String, u64>,
    remote: &BTreeMap<String, u64>,
    node_id: &str,
) {
    for (k, &v) in remote {
        let cur = local.entry(k.clone()).or_insert(0);
        if v > *cur {
            *cur = v;
        }
    }
    let next = local.get(node_id).copied().unwrap_or(0) + 1;
    local.insert(node_id.to_string(), next);
}
