//! Numerically stable softmax, temperature scaling, and deterministic top-p sampling.

#[derive(Clone, Debug)]
pub struct LcgRng {
    state: u64,
}

impl LcgRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Returns a deterministic float uniformly distributed in `[0.0, 1.0)`.
    pub fn next_f32(&mut self) -> f32 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        // Use top 24 bits for an exact f32 mantissa in [0, 1).
        ((self.state >> 40) as u32) as f32 / (1u32 << 24) as f32
    }
}

/// Computes numerically stable softmax over `logits`.
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max_val.is_finite() {
        let uniform = 1.0 / logits.len() as f32;
        return vec![uniform; logits.len()];
    }
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0f64;
    for &x in logits {
        let e = ((x - max_val) as f64).exp();
        probs.push(e);
        sum += e;
    }
    if sum == 0.0 || !sum.is_finite() {
        let uniform = 1.0 / logits.len() as f32;
        return vec![uniform; logits.len()];
    }
    let inv = 1.0 / sum;
    probs.into_iter().map(|e| (e * inv) as f32).collect()
}

/// Samples a token index using temperature scaling and top-p (nucleus) truncation.
/// `temperature == 0.0` performs greedy argmax without consuming randomness.
pub fn sample_top_p(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    rng: &mut LcgRng,
) -> Result<usize, &'static str> {
    if logits.is_empty() {
        return Err("logits cannot be empty");
    }
    if !temperature.is_finite() || temperature < 0.0 {
        return Err("temperature must be finite and >= 0.0");
    }
    if !top_p.is_finite() || !(top_p > 0.0 && top_p <= 1.0) {
        return Err("top_p must be in (0.0, 1.0]");
    }
    if temperature == 0.0 {
        let (best_idx, _) = logits
            .iter()
            .copied()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |best, cur| {
                if cur.1 > best.1 { cur } else { best }
            });
        return Ok(best_idx);
    }

    let scaled: Vec<f32> = logits.iter().map(|&x| x / temperature).collect();
    let probs = softmax(&scaled);

    let mut ranked: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
    ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut cum = 0.0f32;
    let mut keep = 0usize;
    for &(_, p) in &ranked {
        cum += p;
        keep += 1;
        if cum >= top_p {
            break;
        }
    }
    let nucleus = &ranked[..keep];
    let norm: f32 = nucleus.iter().map(|&(_, p)| p).sum();
    let threshold = rng.next_f32() * norm;

    let mut acc = 0.0f32;
    for &(idx, p) in nucleus {
        acc += p;
        if acc > threshold {
            return Ok(idx);
        }
    }
    Ok(nucleus[nucleus.len() - 1].0)
}
