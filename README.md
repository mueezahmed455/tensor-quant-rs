# tensor-quant-rs

[![CI](https://github.com/mueezahmed455/tensor-quant-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/mueezahmed455/tensor-quant-rs/actions/workflows/ci.yml)

Pure-`std` Rust (edition 2024, zero external crates) primitives for weight quantization, tensor serialization headers, static KV caching, and nucleus sampling.

## Implemented

- **IEEE-754 `f32 <-> f16`** (`src/fp16.rs`): round-to-nearest-even conversion handling normals, signed zeros, subnormals, overflow, infinities, and quiet NaNs (verified across all 65,536 `f16` bit patterns).
- **Group-wise symmetric quantization (`GROUP_SIZE = 32`)** (`src/quant.rs`):
  - `Q8Block`: 32 `i8` weights + `f16` scale (34 bytes/block, ~3.76× compression vs `f32`).
  - `Q4Block`: 16 packed bytes (32 signed nibbles in `[-8, 7]` stored offset by `+8`) + `f16` scale (18 bytes/block, ~7.11× compression vs `f32`).
  - `dot_q8_f32`, `dot_q4_f32`, `matvec_q8_f32`, `matvec_q4_f32`, byte serializers, and `error_metrics` (`max_abs_err`, `rmse`).
- **Safetensors header parser** (`src/safetensors.rs`): parses `[u64 LE header_len][JSON header]` with strict JSON validation, UTF-8 checks, duplicate-key rejection, payload bounds checking, and overlap detection.
- **GGUF v3 binary writer** (`src/gguf.rs`): emits `GGUF` magic, version `3`, metadata KV entries (`U32`, `F32`, `String`, `U64`), tensor info descriptors with size validation, 32-byte alignment padding, and payload bytes.
- **Static KV cache** (`src/kv_cache.rs`): pre-allocated flat `k` and `v` `Vec<f32>` buffers (`max_seq * kv_dim`) with bounds-checked, zero-allocation `write(pos, k, v)` and `slice(len)`.
- **Sampling** (`src/sample.rs`): numerically stable `softmax`, temperature scaling, greedy `temperature == 0.0` path, and deterministic top-p (nucleus) sampling backed by a 64-bit LCG PRNG.

## Usage

```bash
cargo test
cargo run
```

## Scope Note

This crate is a focused, single-threaded, zero-dependency implementation of the core low-level building blocks listed above. It does **not** include:

- Rayon parallelism or architecture-specific SIMD kernels (NEON/AVX2).
- Full transformer/Llama graph execution, tokenization, or memory-mapped model loading.
- Ring-buffer wrap/eviction inside `KvCache` (writes are strictly bounds-checked against `max_seq`).

Those remain future extensions outside this crate's scope.
