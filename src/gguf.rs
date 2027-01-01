//! Minimal GGUF v3 binary writer with 32-byte alignment padding.

use crate::quant::{GROUP_SIZE, Q4_BLOCK_BYTES, Q8_BLOCK_BYTES};

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const GGUF_VERSION: u32 = 3;
pub const GGUF_ALIGNMENT: usize = 32;

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 8,
}

impl GgmlType {
    pub fn expected_bytes(self, elem_count: usize) -> Result<usize, &'static str> {
        match self {
            GgmlType::F32 => elem_count.checked_mul(4).ok_or("byte size overflow"),
            GgmlType::F16 => elem_count.checked_mul(2).ok_or("byte size overflow"),
            GgmlType::Q4_0 => {
                if !elem_count.is_multiple_of(GROUP_SIZE) {
                    return Err("Q4_0 element count must be a multiple of 32");
                }
                (elem_count / GROUP_SIZE)
                    .checked_mul(Q4_BLOCK_BYTES)
                    .ok_or("byte size overflow")
            }
            GgmlType::Q8_0 => {
                if !elem_count.is_multiple_of(GROUP_SIZE) {
                    return Err("Q8_0 element count must be a multiple of 32");
                }
                (elem_count / GROUP_SIZE)
                    .checked_mul(Q8_BLOCK_BYTES)
                    .ok_or("byte size overflow")
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum MetadataValue {
    U32(u32),
    F32(f32),
    String(String),
    U64(u64),
}

impl MetadataValue {
    fn type_id(&self) -> u32 {
        match self {
            MetadataValue::U32(_) => 4,
            MetadataValue::F32(_) => 6,
            MetadataValue::String(_) => 8,
            MetadataValue::U64(_) => 10,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GgufTensor<'a> {
    pub name: &'a str,
    pub dims: &'a [u64],
    pub ggml_type: GgmlType,
    pub data: &'a [u8],
}

fn push_string(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn align_up(n: usize, align: usize) -> usize {
    let rem = n % align;
    if rem == 0 { n } else { n + (align - rem) }
}

/// Serializes metadata and tensors into an in-memory GGUF v3 binary buffer.
pub fn write_gguf(
    metadata: &[(&str, MetadataValue)],
    tensors: &[GgufTensor<'_>],
) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    buf.extend_from_slice(GGUF_MAGIC);
    buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(metadata.len() as u64).to_le_bytes());

    for (key, val) in metadata {
        push_string(&mut buf, key);
        buf.extend_from_slice(&val.type_id().to_le_bytes());
        match val {
            MetadataValue::U32(v) => buf.extend_from_slice(&v.to_le_bytes()),
            MetadataValue::F32(v) => buf.extend_from_slice(&v.to_le_bytes()),
            MetadataValue::String(s) => push_string(&mut buf, s),
            MetadataValue::U64(v) => buf.extend_from_slice(&v.to_le_bytes()),
        }
    }

    let mut rel_offset: usize = 0;
    for t in tensors {
        if t.dims.is_empty() {
            return Err(format!("tensor '{}' must have at least 1 dimension", t.name));
        }
        let mut elem_count = 1usize;
        for &d in t.dims {
            let du = usize::try_from(d).map_err(|_| "dimension overflow".to_string())?;
            elem_count = elem_count
                .checked_mul(du)
                .ok_or_else(|| format!("element count overflow in tensor '{}'", t.name))?;
        }
        let expected = t
            .ggml_type
            .expected_bytes(elem_count)
            .map_err(|e| format!("tensor '{}': {e}", t.name))?;
        if t.data.len() != expected {
            return Err(format!(
                "tensor '{}' data size mismatch: got {} bytes, expected {}",
                t.name,
                t.data.len(),
                expected
            ));
        }

        push_string(&mut buf, t.name);
        buf.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in t.dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&(t.ggml_type as u32).to_le_bytes());
        buf.extend_from_slice(&(rel_offset as u64).to_le_bytes());
        rel_offset = align_up(rel_offset + t.data.len(), GGUF_ALIGNMENT);
    }

    // Pad header so tensor data begins on a 32-byte boundary.
    let padded_header = align_up(buf.len(), GGUF_ALIGNMENT);
    buf.resize(padded_header, 0);

    for t in tensors {
        buf.extend_from_slice(t.data);
        let padded_end = align_up(buf.len(), GGUF_ALIGNMENT);
        buf.resize(padded_end, 0);
    }

    Ok(buf)
}
