use tensor_quant_rs::fp16::{f16_to_f32, f32_to_f16};
use tensor_quant_rs::gguf::{GGUF_ALIGNMENT, GgufTensor, GgmlType, MetadataValue, write_gguf};
use tensor_quant_rs::kv_cache::{KvCache, KvCacheError};
use tensor_quant_rs::quant::{
    GROUP_SIZE, dequantize_q4, dequantize_q8, dot_q4_f32, dot_q8_f32, error_metrics,
    matvec_q4_f32, matvec_q8_f32, quantize_q4, quantize_q4_block, quantize_q8, quantize_q8_block,
    serialize_q4, serialize_q8,
};
use tensor_quant_rs::safetensors::parse_header;
use tensor_quant_rs::sample::{LcgRng, sample_top_p, softmax};

fn build_safetensors(header_json: &str, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + header_json.len() + payload.len());
    out.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    out.extend_from_slice(header_json.as_bytes());
    out.extend_from_slice(payload);
    out
}

#[test]
fn fp16_edge_cases_and_exhaustive_roundtrip() {
    // Signed zeros
    assert_eq!(f32_to_f16(0.0), 0x0000);
    assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
    assert_eq!(f32_to_f16(-0.0), 0x8000);
    assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());

    // Exact representable normals
    assert_eq!(f16_to_f32(f32_to_f16(1.0)), 1.0);
    assert_eq!(f16_to_f32(f32_to_f16(-3.5)), -3.5);
    assert_eq!(f16_to_f32(f32_to_f16(65504.0)), 65504.0);

    // Subnormal: smallest positive f16 is 2^-24
    let smallest_sub = 2.0f32.powi(-24);
    assert_eq!(f32_to_f16(smallest_sub), 0x0001);
    assert_eq!(f16_to_f32(0x0001), smallest_sub);
    // Exact half of smallest subnormal rounds to even (0)
    assert_eq!(f32_to_f16(2.0f32.powi(-25)), 0x0000);
    // Slightly above half rounds up to 0x0001
    assert_eq!(f32_to_f16(2.0f32.powi(-25) * 1.01), 0x0001);
    // Largest subnormal
    let largest_sub = f16_to_f32(0x03FF);
    assert_eq!(f32_to_f16(largest_sub), 0x03FF);

    // Overflow & infinities
    assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
    assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xFC00);
    assert_eq!(f32_to_f16(100_000.0), 0x7C00);
    assert_eq!(f32_to_f16(-100_000.0), 0xFC00);
    assert!(f16_to_f32(0x7C00).is_infinite() && f16_to_f32(0x7C00).is_sign_positive());
    assert!(f16_to_f32(0xFC00).is_infinite() && f16_to_f32(0xFC00).is_sign_negative());

    // NaN preserves NaN-ness and sign
    let h_nan = f32_to_f16(f32::NAN);
    assert!(f16_to_f32(h_nan).is_nan());

    // Exhaustive roundtrip across all 65,536 f16 bit patterns
    for bits in 0u16..=u16::MAX {
        let f = f16_to_f32(bits);
        let rt = f32_to_f16(f);
        if f.is_nan() {
            let rt_f = f16_to_f32(rt);
            assert!(rt_f.is_nan());
            assert_eq!(rt & 0x8000, bits & 0x8000);
        } else {
            assert_eq!(rt, bits, "roundtrip mismatch for f16 bits {bits:#06x}");
        }
    }
}

#[test]
fn q8_and_q4_quantization_bounds_and_dot_accuracy() {
    let mut rng = LcgRng::new(12345);
    let len = GROUP_SIZE * 16;
    let w: Vec<f32> = (0..len).map(|_| rng.next_f32() * 4.0 - 2.0).collect();
    let x: Vec<f32> = (0..len).map(|_| rng.next_f32() * 2.0 - 1.0).collect();

    // Reject non-multiple of GROUP_SIZE
    assert!(quantize_q8(&w[..31]).is_err());
    assert!(quantize_q4(&w[..31]).is_err());

    // Zero block produces zeros without NaN
    let zeros = vec![0.0f32; GROUP_SIZE];
    let z8 = quantize_q8(&zeros).unwrap();
    let z4 = quantize_q4(&zeros).unwrap();
    assert!(dequantize_q8(&z8).iter().all(|&v| v == 0.0));
    assert!(dequantize_q4(&z4).iter().all(|&v| v == 0.0));

    let q8 = quantize_q8(&w).unwrap();
    let q4 = quantize_q4(&w).unwrap();

    // Verify nibble bounds in [-8, 7]
    for b in &q4 {
        for &byte in &b.qs {
            let q0 = (byte & 0x0F) as i8 - 8;
            let q1 = ((byte >> 4) & 0x0F) as i8 - 8;
            assert!((-8..=7).contains(&q0));
            assert!((-8..=7).contains(&q1));
        }
    }

    let r8 = dequantize_q8(&q8);
    let r4 = dequantize_q4(&q4);
    let e8 = error_metrics(&w, &r8).unwrap();
    let e4 = error_metrics(&w, &r4).unwrap();
    assert!(e8.rmse < 0.02, "Q8 RMSE too high: {}", e8.rmse);
    assert!(e4.rmse < 0.20, "Q4 RMSE too high: {}", e4.rmse);
    assert!(e8.rmse < e4.rmse);

    let ref_dot: f32 = w.iter().zip(&x).map(|(a, b)| a * b).sum();
    let d8 = dot_q8_f32(&q8, &x).unwrap();
    let d4 = dot_q4_f32(&q4, &x).unwrap();
    let r8_dot: f32 = r8.iter().zip(&x).map(|(a, b)| a * b).sum();
    let r4_dot: f32 = r4.iter().zip(&x).map(|(a, b)| a * b).sum();

    assert!((d8 - r8_dot).abs() < 1e-3);
    assert!((d4 - r4_dot).abs() < 1e-3);
    assert!((d8 - ref_dot).abs() < 0.5);
    assert!((d4 - ref_dot).abs() < 4.0);

    // Matvec matches per-row dot product
    let rows = 4;
    let cols = GROUP_SIZE * 4;
    let mut out8 = vec![0.0f32; rows];
    let mut out4 = vec![0.0f32; rows];
    matvec_q8_f32(&q8, &x[..cols], &mut out8).unwrap();
    matvec_q4_f32(&q4, &x[..cols], &mut out4).unwrap();
    for r in 0..rows {
        let b_start = r * 4;
        assert!((out8[r] - dot_q8_f32(&q8[b_start..b_start + 4], &x[..cols]).unwrap()).abs() < 1e-6);
        assert!((out4[r] - dot_q4_f32(&q4[b_start..b_start + 4], &x[..cols]).unwrap()).abs() < 1e-6);
    }
}

#[test]
fn safetensors_valid_and_invalid_headers() {
    let valid_json = r#"{"__metadata__":{"format":"pt"},"a":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"b":{"dtype":"F16","shape":[4],"data_offsets":[16,24]}}"#;
    let raw = build_safetensors(valid_json, &[0u8; 24]);
    let parsed = parse_header(&raw).unwrap();
    assert_eq!(parsed.tensors.len(), 2);
    assert_eq!(parsed.tensors[0].name, "a");
    assert_eq!(parsed.tensors[0].dtype, "F32");
    assert_eq!(parsed.tensors[0].shape, vec![2, 2]);
    assert_eq!(parsed.tensors[0].data_offsets, (0, 16));
    assert_eq!(parsed.tensors[1].name, "b");
    assert_eq!(parsed.tensors[1].data_offsets, (16, 24));

    // Truncated prefix
    assert!(parse_header(&[1, 2, 3]).is_err());

    // Header length larger than buffer
    let mut trunc = Vec::new();
    trunc.extend_from_slice(&100u64.to_le_bytes());
    trunc.extend_from_slice(b"{}");
    assert!(parse_header(&trunc).is_err());

    // Offset beyond payload length
    let oob = build_safetensors(
        r#"{"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#,
        &[0u8; 8],
    );
    assert!(parse_header(&oob).is_err());

    // Overlapping offsets
    let overlap = build_safetensors(
        r#"{"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"b":{"dtype":"F32","shape":[4],"data_offsets":[12,28]}}"#,
        &[0u8; 32],
    );
    assert!(parse_header(&overlap).is_err());

    // Malformed JSON
    let bad_json = build_safetensors(r#"{"a":{"dtype":"F32",}}"#, &[0u8; 0]);
    assert!(parse_header(&bad_json).is_err());

    // Reversed offsets
    let reversed = build_safetensors(
        r#"{"a":{"dtype":"F32","shape":[4],"data_offsets":[16,8]}}"#,
        &[0u8; 16],
    );
    assert!(parse_header(&reversed).is_err());
}

#[test]
fn gguf_v3_header_and_alignment() {
    let w = vec![0.5f32; GROUP_SIZE * 2];
    let q8 = quantize_q8(&w).unwrap();
    let q8_bytes = serialize_q8(&q8);
    let q4 = quantize_q4(&w).unwrap();
    let q4_bytes = serialize_q4(&q4);

    let meta = [
        ("general.name", MetadataValue::String("unit".into())),
        ("general.alignment", MetadataValue::U32(32)),
        ("model.scale", MetadataValue::F32(1.0)),
        ("model.tokens", MetadataValue::U64(4096)),
    ];
    let dims = [2u64, GROUP_SIZE as u64];
    let tensors = [
        GgufTensor {
            name: "t_q8",
            dims: &dims,
            ggml_type: GgmlType::Q8_0,
            data: &q8_bytes,
        },
        GgufTensor {
            name: "t_q4",
            dims: &dims,
            ggml_type: GgmlType::Q4_0,
            data: &q4_bytes,
        },
    ];

    let bytes = write_gguf(&meta, &tensors).unwrap();
    assert_eq!(&bytes[0..4], b"GGUF");
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 3);
    assert_eq!(u64::from_le_bytes(bytes[8..16].try_into().unwrap()), 2);
    assert_eq!(u64::from_le_bytes(bytes[16..24].try_into().unwrap()), 4);
    assert_eq!(bytes.len() % GGUF_ALIGNMENT, 0);

    // Mismatched payload size is rejected
    let bad = [GgufTensor {
        name: "bad",
        dims: &dims,
        ggml_type: GgmlType::Q8_0,
        data: &q8_bytes[..10],
    }];
    assert!(write_gguf(&[], &bad).is_err());
}

#[test]
fn kv_cache_bounds_and_roundtrip() {
    let mut cache = KvCache::new(4, 3);
    assert_eq!(cache.len(), 0);
    assert!(cache.is_empty());

    cache.write(0, &[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).unwrap();
    cache.write(2, &[7.0, 8.0, 9.0], &[10.0, 11.0, 12.0]).unwrap();
    assert_eq!(cache.len(), 3);

    let (k, v) = cache.slice(3).unwrap();
    assert_eq!(k, &[1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 7.0, 8.0, 9.0]);
    assert_eq!(v, &[4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 10.0, 11.0, 12.0]);

    assert_eq!(
        cache.write(4, &[0.0; 3], &[0.0; 3]),
        Err(KvCacheError::OutOfBounds { pos: 4, max_seq: 4 })
    );
    assert_eq!(
        cache.write(0, &[0.0; 2], &[0.0; 3]),
        Err(KvCacheError::DimMismatch { got: 2, expected: 3 })
    );
    assert_eq!(
        cache.slice(5),
        Err(KvCacheError::SliceOutOfBounds { len: 5, max_seq: 4 })
    );

    cache.clear();
    assert_eq!(cache.len(), 0);
}

#[test]
fn softmax_stability_and_top_p_determinism() {
    // Large logits must not overflow to NaN
    let probs = softmax(&[1000.0, 1001.0, 999.0]);
    let sum: f32 = probs.iter().sum();
    assert!((sum - 1.0).abs() < 1e-5);
    assert!(probs.iter().all(|p| p.is_finite() && *p > 0.0));
    assert!(probs[1] > probs[0] && probs[0] > probs[2]);

    // Empty input
    assert!(softmax(&[]).is_empty());

    // Deterministic top-p sequence for same seed
    let logits = [0.1f32, 3.0, 2.5, -1.0, 2.8];
    let mut r1 = LcgRng::new(777);
    let mut r2 = LcgRng::new(777);
    let s1: Vec<usize> = (0..16)
        .map(|_| sample_top_p(&logits, 0.9, 0.85, &mut r1).unwrap())
        .collect();
    let s2: Vec<usize> = (0..16)
        .map(|_| sample_top_p(&logits, 0.9, 0.85, &mut r2).unwrap())
        .collect();
    assert_eq!(s1, s2);

    // Low top_p keeps only the argmax token
    let mut r3 = LcgRng::new(999);
    for _ in 0..8 {
        assert_eq!(sample_top_p(&logits, 1.0, 0.1, &mut r3).unwrap(), 1);
    }

    // temperature == 0 is greedy argmax
    assert_eq!(sample_top_p(&logits, 0.0, 1.0, &mut r3).unwrap(), 1);

    // Invalid parameters rejected
    assert!(sample_top_p(&[], 1.0, 0.9, &mut r3).is_err());
    assert!(sample_top_p(&logits, -0.1, 0.9, &mut r3).is_err());
    assert!(sample_top_p(&logits, 1.0, 0.0, &mut r3).is_err());
    assert!(sample_top_p(&logits, 1.0, 1.1, &mut r3).is_err());
}

#[test]
fn quantize_rejects_non_finite_inputs() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut data = vec![0.5f32; GROUP_SIZE];
        data[7] = bad;
        assert!(quantize_q8(&data).is_err());
        assert!(quantize_q4(&data).is_err());
    }
}

#[test]
#[should_panic(expected = "non-finite")]
fn quantize_q8_block_panics_on_nan() {
    let mut data = [0.0f32; GROUP_SIZE];
    data[0] = f32::NAN;
    let _ = quantize_q8_block(&data);
}

#[test]
#[should_panic(expected = "non-finite")]
fn quantize_q4_block_panics_on_inf() {
    let mut data = [0.0f32; GROUP_SIZE];
    data[0] = f32::INFINITY;
    let _ = quantize_q4_block(&data);
}
