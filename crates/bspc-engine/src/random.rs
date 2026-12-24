//! Random numbers for Monte Carlo uncertainty propagation.

use std::collections::hash_map::RandomState;
use std::f64::consts::TAU;
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicU64, Ordering};

/// Generate a non-deterministic 64-bit random seed from OS entropy (`RandomState`)
/// mixed with a monotonic counter so consecutive calls are distinct.
pub fn random_seed() -> u64 {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    RandomState::new().hash_one(seq)
}

/// Deterministic SplitMix64 PRNG for reproducible Monte Carlo uncertainty propagation.
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform sample in `(0, 1)`.
    fn next_unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / (1u64 << 53) as f64)
    }

    /// Standard normal sample $\mathcal{N}(0, 1)$ via Box-Muller transform.
    pub fn next_normal(&mut self) -> f64 {
        let u1 = self.next_unit();
        let u2 = self.next_unit();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }
}
