//! Static pre-allocated KV cache with zero heap allocations on write.

use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KvCacheError {
    OutOfBounds { pos: usize, max_seq: usize },
    DimMismatch { got: usize, expected: usize },
    SliceOutOfBounds { len: usize, max_seq: usize },
}

impl fmt::Display for KvCacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KvCacheError::OutOfBounds { pos, max_seq } => {
                write!(f, "position {pos} out of bounds for max_seq {max_seq}")
            }
            KvCacheError::DimMismatch { got, expected } => {
                write!(f, "vector dim mismatch: got {got}, expected {expected}")
            }
            KvCacheError::SliceOutOfBounds { len, max_seq } => {
                write!(f, "slice len {len} exceeds max_seq {max_seq}")
            }
        }
    }
}

impl std::error::Error for KvCacheError {}

pub struct KvCache {
    max_seq: usize,
    kv_dim: usize,
    k: Vec<f32>,
    v: Vec<f32>,
    len: usize,
}

impl KvCache {
    pub fn new(max_seq: usize, kv_dim: usize) -> Self {
        let cap = max_seq
            .checked_mul(kv_dim)
            .expect("KV cache capacity overflow");
        Self {
            max_seq,
            kv_dim,
            k: vec![0.0; cap],
            v: vec![0.0; cap],
            len: 0,
        }
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_dim
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Writes key/value vectors at `pos` in place without allocating.
    pub fn write(&mut self, pos: usize, k: &[f32], v: &[f32]) -> Result<(), KvCacheError> {
        if pos >= self.max_seq {
            return Err(KvCacheError::OutOfBounds {
                pos,
                max_seq: self.max_seq,
            });
        }
        if k.len() != self.kv_dim {
            return Err(KvCacheError::DimMismatch {
                got: k.len(),
                expected: self.kv_dim,
            });
        }
        if v.len() != self.kv_dim {
            return Err(KvCacheError::DimMismatch {
                got: v.len(),
                expected: self.kv_dim,
            });
        }
        let start = pos * self.kv_dim;
        let end = start + self.kv_dim;
        self.k[start..end].copy_from_slice(k);
        self.v[start..end].copy_from_slice(v);
        if pos + 1 > self.len {
            self.len = pos + 1;
        }
        Ok(())
    }

    /// Returns flat `(k, v)` slices covering positions `[0..len]`.
    pub fn slice(&self, len: usize) -> Result<(&[f32], &[f32]), KvCacheError> {
        if len > self.max_seq {
            return Err(KvCacheError::SliceOutOfBounds {
                len,
                max_seq: self.max_seq,
            });
        }
        let end = len * self.kv_dim;
        Ok((&self.k[..end], &self.v[..end]))
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }
}
