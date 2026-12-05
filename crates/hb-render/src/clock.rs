//! `Instant` for timing stats. `std::time::Instant::now()` panics on `wasm32-unknown-unknown` (no clock
//! without JS), so there it is a stub whose `elapsed()` is zero; callers time the whole call in JS instead.

#[cfg(not(target_arch = "wasm32"))]
pub use std::time::Instant;

#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy, Debug)]
pub struct Instant;

#[cfg(target_arch = "wasm32")]
impl Instant {
    pub fn now() -> Self {
        Instant
    }

    pub fn elapsed(&self) -> std::time::Duration {
        std::time::Duration::ZERO
    }
}
