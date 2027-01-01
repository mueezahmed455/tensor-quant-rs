use tensor_quant_rs::gguf::{GGUF_ALIGNMENT, GgufTensor, GgmlType, MetadataValue, write_gguf};
use tensor_quant_rs::kv_cache::KvCache;
use tensor_quant_rs::quant::{
    Q4_BLOCK_BYTES, Q8_BLOCK_BYTES, dequantize_q4, dequantize_q8, dot_q4_f32, dot_q8_f32,
    error_metrics, matvec_q4_f32, matvec_q8_f32, quantize_q4, quantize_q8, serialize_q4,
    serialize_q8,
};
use tensor_quant_rs::sample::{LcgRng, sample_top_p, softmax};

fn synthetic_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut rng = LcgRng::new(seed);
    (0..len).map(|_| (rng.next_f32() * 2.0 - 1.0) * scale).collect()
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let n = 1024;
    let weights = synthetic_vec(n, 0xC0FFEE, 1.5);
    let input = synthetic_vec(n, 0xBEEF, 0.8);
    let f32_bytes = n * std::mem::size_of::<f32>();

    let q8 = quantize_q8(&weights)?;
    let q8_recon = dequantize_q8(&q8);
    let q8_err = error_metrics(&weights, &q8_recon)?;
    let q8_bytes = q8.len() * Q8_BLOCK_BYTES;

    let q4 = quantize_q4(&weights)?;
    let q4_recon = dequantize_q4(&q4);
    let q4_err = error_metrics(&weights, &q4_recon)?;
    let q4_bytes = q4.len() * Q4_BLOCK_BYTES;

    let ref_dot = dot_f32(&weights, &input);
    let q8_dot = dot_q8_f32(&q8, &input)?;
    let q4_dot = dot_q4_f32(&q4, &input)?;

    println!("=== tensor-quant-rs demo (n = {n}) ===");
    println!(
        "f32 size : {f32_bytes} bytes | ref dot = {ref_dot:.6}"
    );
    println!(
        "Q8_0     : {q8_bytes} bytes ({:.2}x) | max_abs_err = {:.6} | rmse = {:.6} | dot = {q8_dot:.6} (abs_err = {:.6})",
        f32_bytes as f64 / q8_bytes as f64,
        q8_err.max_abs_err,
        q8_err.rmse,
        (ref_dot - q8_dot).abs()
    );
    println!(
        "Q4_0     : {q4_bytes} bytes ({:.2}x) | max_abs_err = {:.6} | rmse = {:.6} | dot = {q4_dot:.6} (abs_err = {:.6})",
        f32_bytes as f64 / q4_bytes as f64,
        q4_err.max_abs_err,
        q4_err.rmse,
        (ref_dot - q4_dot).abs()
    );

    // Small 4x256 quantized matvec check
    let rows = 4usize;
    let cols = 256usize;
    let mat_x = &input[..cols];
    let mut out_q8 = vec![0.0f32; rows];
    let mut out_q4 = vec![0.0f32; rows];
    matvec_q8_f32(&q8, mat_x, &mut out_q8)?;
    matvec_q4_f32(&q4, mat_x, &mut out_q4)?;
    println!("matvec Q8 (4x{cols}): {:?}", out_q8.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>());
    println!("matvec Q4 (4x{cols}): {:?}", out_q4.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>());

    // In-memory GGUF v3 serialization
    let q8_raw = serialize_q8(&q8);
    let q4_raw = serialize_q4(&q4);
    let dims = [rows as u64, cols as u64];
    let meta = [
        ("general.architecture", MetadataValue::String("demo".into())),
        ("general.alignment", MetadataValue::U32(GGUF_ALIGNMENT as u32)),
    ];
    let tensors = [
        GgufTensor {
            name: "w_q8",
            dims: &dims,
            ggml_type: GgmlType::Q8_0,
            data: &q8_raw,
        },
        GgufTensor {
            name: "w_q4",
            dims: &dims,
            ggml_type: GgmlType::Q4_0,
            data: &q4_raw,
        },
    ];
    let gguf_bytes = write_gguf(&meta, &tensors)?;
    let magic = std::str::from_utf8(&gguf_bytes[..4])?;
    let version = u32::from_le_bytes(gguf_bytes[4..8].try_into()?);
    println!(
        "GGUF v{version}  : magic='{magic}' total={} bytes (32-byte aligned: {})",
        gguf_bytes.len(),
        gguf_bytes.len().is_multiple_of(GGUF_ALIGNMENT)
    );

    // Static KV cache write & readback
    let mut kv = KvCache::new(8, 4);
    kv.write(0, &[1.0, 2.0, 3.0, 4.0], &[0.5, 0.25, 0.125, 0.0])?;
    kv.write(1, &[5.0, 6.0, 7.0, 8.0], &[1.0, 0.5, 0.25, 0.125])?;
    let (k_slice, v_slice) = kv.slice(2)?;
    println!("KV cache : len={} k_elems={} v_elems={}", kv.len(), k_slice.len(), v_slice.len());

    // Softmax + deterministic top-p sampling
    let logits = [0.2f32, 2.4, 1.8, -0.5, 2.1, 0.9];
    let probs = softmax(&logits);
    let mut rng = LcgRng::new(42);
    let samples: Vec<usize> = (0..6)
        .map(|_| sample_top_p(&logits, 0.8, 0.9, &mut rng))
        .collect::<Result<_, _>>()?;
    println!(
        "softmax  : {:?}",
        probs.iter().map(|p| format!("{p:.3}")).collect::<Vec<_>>()
    );
    println!("top-p    : sampled tokens (seed=42, temp=0.8, p=0.9) = {samples:?}");

    Ok(())
}
