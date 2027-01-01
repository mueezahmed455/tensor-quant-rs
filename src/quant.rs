//! Group-wise symmetric block quantization (Q8_0 and Q4_0 style, GROUP_SIZE = 32).

use crate::fp16::{f16_to_f32, f32_to_f16};

pub const GROUP_SIZE: usize = 32;
pub const Q8_BLOCK_BYTES: usize = 2 + GROUP_SIZE; // 34 bytes
pub const Q4_BLOCK_BYTES: usize = 2 + GROUP_SIZE / 2; // 18 bytes

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q8Block {
    pub scale: u16, // IEEE-754 f16 bits
    pub weights: [i8; GROUP_SIZE],
}

impl Q8Block {
    pub fn to_bytes(self) -> [u8; Q8_BLOCK_BYTES] {
        let mut out = [0u8; Q8_BLOCK_BYTES];
        let s = self.scale.to_le_bytes();
        out[0] = s[0];
        out[1] = s[1];
        for (dst, &w) in out[2..].iter_mut().zip(&self.weights) {
            *dst = w as u8;
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4Block {
    pub scale: u16, // IEEE-754 f16 bits
    /// 32 signed 4-bit weights in [-8, 7], stored offset by +8:
    /// low nibble = index 2*i, high nibble = index 2*i + 1.
    pub qs: [u8; GROUP_SIZE / 2],
}

impl Q4Block {
    pub fn to_bytes(self) -> [u8; Q4_BLOCK_BYTES] {
        let mut out = [0u8; Q4_BLOCK_BYTES];
        let s = self.scale.to_le_bytes();
        out[0] = s[0];
        out[1] = s[1];
        out[2..].copy_from_slice(&self.qs);
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ErrorMetrics {
    pub max_abs_err: f32,
    pub rmse: f32,
}

fn max_abs(vals: &[f32]) -> f32 {
    vals.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()))
}

pub fn quantize_q8_block(src: &[f32; GROUP_SIZE]) -> Q8Block {
    assert!(
        src.iter().all(|v| v.is_finite()),
        "input contains non-finite value (NaN or Inf)"
    );
    let amax = max_abs(src);
    let scale = f32_to_f16(amax / 127.0);
    let s = f16_to_f32(scale);
    let mut weights = [0i8; GROUP_SIZE];
    if s > 0.0 {
        let inv = 1.0 / s;
        for (dst, &x) in weights.iter_mut().zip(src) {
            *dst = (x * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
    Q8Block { scale, weights }
}

pub fn quantize_q8(src: &[f32]) -> Result<Vec<Q8Block>, &'static str> {
    if !src.len().is_multiple_of(GROUP_SIZE) {
        return Err("input length must be a multiple of GROUP_SIZE (32)");
    }
    if src.iter().any(|v| !v.is_finite()) {
        return Err("input contains non-finite value (NaN or Inf)");
    }
    let mut blocks = Vec::with_capacity(src.len() / GROUP_SIZE);
    for chunk in src.chunks_exact(GROUP_SIZE) {
        let arr: &[f32; GROUP_SIZE] = chunk.try_into().unwrap();
        blocks.push(quantize_q8_block(arr));
    }
    Ok(blocks)
}

pub fn dequantize_q8(blocks: &[Q8Block]) -> Vec<f32> {
    let mut out = Vec::with_capacity(blocks.len() * GROUP_SIZE);
    for b in blocks {
        let s = f16_to_f32(b.scale);
        for &w in &b.weights {
            out.push(f32::from(w) * s);
        }
    }
    out
}

pub fn dot_q8_f32(blocks: &[Q8Block], x: &[f32]) -> Result<f32, &'static str> {
    if x.len() != blocks.len() * GROUP_SIZE {
        return Err("activation length must equal blocks.len() * GROUP_SIZE");
    }
    let mut acc = 0.0f32;
    for (b, xc) in blocks.iter().zip(x.chunks_exact(GROUP_SIZE)) {
        let s = f16_to_f32(b.scale);
        let mut block_sum = 0.0f32;
        for (&w, &xv) in b.weights.iter().zip(xc) {
            block_sum += f32::from(w) * xv;
        }
        acc += s * block_sum;
    }
    Ok(acc)
}

/// Matrix-vector product `out[r] = dot(row_r, x)` over row-major Q8 blocks.
pub fn matvec_q8_f32(rows: &[Q8Block], x: &[f32], out: &mut [f32]) -> Result<(), &'static str> {
    if !x.len().is_multiple_of(GROUP_SIZE) {
        return Err("input vector length must be a multiple of GROUP_SIZE");
    }
    let blocks_per_row = x.len() / GROUP_SIZE;
    if blocks_per_row == 0 {
        return if out.is_empty() && rows.is_empty() {
            Ok(())
        } else {
            Err("empty input vector with non-empty matrix/output")
        };
    }
    if rows.len() != out.len() * blocks_per_row {
        return Err("matrix block count does not match out.len() * (x.len() / GROUP_SIZE)");
    }
    for (row, dst) in rows.chunks_exact(blocks_per_row).zip(out.iter_mut()) {
        *dst = dot_q8_f32(row, x)?;
    }
    Ok(())
}

pub fn quantize_q4_block(src: &[f32; GROUP_SIZE]) -> Q4Block {
    assert!(
        src.iter().all(|v| v.is_finite()),
        "input contains non-finite value (NaN or Inf)"
    );
    let amax = max_abs(src);
    // Dividing by 7.0 fits both +amax and -amax within signed 4-bit range [-8, 7].
    let scale = f32_to_f16(amax / 7.0);
    let s = f16_to_f32(scale);
    let mut qs = [0x88u8; GROUP_SIZE / 2]; // 0 encoded as offset 8 in both nibbles
    if s > 0.0 {
        let inv = 1.0 / s;
        for (i, dst) in qs.iter_mut().enumerate() {
            let q0 = ((src[2 * i] * inv).round().clamp(-8.0, 7.0) as i8 + 8) as u8;
            let q1 = ((src[2 * i + 1] * inv).round().clamp(-8.0, 7.0) as i8 + 8) as u8;
            *dst = q0 | (q1 << 4);
        }
    }
    Q4Block { scale, qs }
}

pub fn quantize_q4(src: &[f32]) -> Result<Vec<Q4Block>, &'static str> {
    if !src.len().is_multiple_of(GROUP_SIZE) {
        return Err("input length must be a multiple of GROUP_SIZE (32)");
    }
    if src.iter().any(|v| !v.is_finite()) {
        return Err("input contains non-finite value (NaN or Inf)");
    }
    let mut blocks = Vec::with_capacity(src.len() / GROUP_SIZE);
    for chunk in src.chunks_exact(GROUP_SIZE) {
        let arr: &[f32; GROUP_SIZE] = chunk.try_into().unwrap();
        blocks.push(quantize_q4_block(arr));
    }
    Ok(blocks)
}

pub fn dequantize_q4(blocks: &[Q4Block]) -> Vec<f32> {
    let mut out = Vec::with_capacity(blocks.len() * GROUP_SIZE);
    for b in blocks {
        let s = f16_to_f32(b.scale);
        for &byte in &b.qs {
            let q0 = f32::from((byte & 0x0F) as i8 - 8);
            let q1 = f32::from(((byte >> 4) & 0x0F) as i8 - 8);
            out.push(q0 * s);
            out.push(q1 * s);
        }
    }
    out
}

pub fn dot_q4_f32(blocks: &[Q4Block], x: &[f32]) -> Result<f32, &'static str> {
    if x.len() != blocks.len() * GROUP_SIZE {
        return Err("activation length must equal blocks.len() * GROUP_SIZE");
    }
    let mut acc = 0.0f32;
    for (b, xc) in blocks.iter().zip(x.chunks_exact(GROUP_SIZE)) {
        let s = f16_to_f32(b.scale);
        let mut block_sum = 0.0f32;
        for (i, &byte) in b.qs.iter().enumerate() {
            let q0 = f32::from((byte & 0x0F) as i8 - 8);
            let q1 = f32::from(((byte >> 4) & 0x0F) as i8 - 8);
            block_sum += q0 * xc[2 * i] + q1 * xc[2 * i + 1];
        }
        acc += s * block_sum;
    }
    Ok(acc)
}

/// Matrix-vector product `out[r] = dot(row_r, x)` over row-major Q4 blocks.
pub fn matvec_q4_f32(rows: &[Q4Block], x: &[f32], out: &mut [f32]) -> Result<(), &'static str> {
    if !x.len().is_multiple_of(GROUP_SIZE) {
        return Err("input vector length must be a multiple of GROUP_SIZE");
    }
    let blocks_per_row = x.len() / GROUP_SIZE;
    if blocks_per_row == 0 {
        return if out.is_empty() && rows.is_empty() {
            Ok(())
        } else {
            Err("empty input vector with non-empty matrix/output")
        };
    }
    if rows.len() != out.len() * blocks_per_row {
        return Err("matrix block count does not match out.len() * (x.len() / GROUP_SIZE)");
    }
    for (row, dst) in rows.chunks_exact(blocks_per_row).zip(out.iter_mut()) {
        *dst = dot_q4_f32(row, x)?;
    }
    Ok(())
}

pub fn serialize_q8(blocks: &[Q8Block]) -> Vec<u8> {
    let mut out = Vec::with_capacity(blocks.len() * Q8_BLOCK_BYTES);
    for &b in blocks {
        out.extend_from_slice(&b.to_bytes());
    }
    out
}

pub fn serialize_q4(blocks: &[Q4Block]) -> Vec<u8> {
    let mut out = Vec::with_capacity(blocks.len() * Q4_BLOCK_BYTES);
    for &b in blocks {
        out.extend_from_slice(&b.to_bytes());
    }
    out
}

pub fn error_metrics(orig: &[f32], recon: &[f32]) -> Result<ErrorMetrics, &'static str> {
    if orig.len() != recon.len() {
        return Err("slice lengths must match");
    }
    if orig.is_empty() {
        return Ok(ErrorMetrics {
            max_abs_err: 0.0,
            rmse: 0.0,
        });
    }
    let mut max_abs_err = 0.0f32;
    let mut sq_sum = 0.0f64;
    for (&a, &b) in orig.iter().zip(recon) {
        let diff = (a - b).abs();
        if diff > max_abs_err {
            max_abs_err = diff;
        }
        let d = f64::from(a - b);
        sq_sum += d * d;
    }
    let rmse = (sq_sum / orig.len() as f64).sqrt() as f32;
    Ok(ErrorMetrics { max_abs_err, rmse })
}
