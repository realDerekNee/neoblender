//! Cycles 5.x full-film adaptive sampling. The threshold in a camera request
//! is the UI value. Film exposure is a separate input.
use serde_json::{json, Value};

use crate::adaptive::Adaptive;
pub(crate) use crate::adaptive::STEP;
pub(crate) const PAUSED: u32 = 1 << 31;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Sampling {
    pub cap: u32,
    pub target: f32,
    rule: Adaptive,
    pub exposure: f32,
    pub first: u32,
}

impl Sampling {
    pub fn request(cap: u32, target: f32) -> Result<Self, String> {
        use neoblender_ir::envvar::var;
        let minimum = var("CAMERA_MIN_SAMPLES")
            .unwrap_or_else(|_| "0".into())
            .parse()
            .map_err(|_| "invalid camera minimum")?;
        let exposure = var("CAMERA_EXPOSURE")
            .unwrap_or_else(|_| "1".into())
            .parse()
            .map_err(|_| "invalid film exposure")?;
        Self::new(cap, target, minimum, exposure)
    }

    fn new(cap: u32, target: f32, minimum: u32, exposure: f32) -> Result<Self, String> {
        if !(1..=1 << 24).contains(&cap)
            || !(0.0..=1.).contains(&target)
            || !exposure.is_finite()
            || exposure < 0.
            || minimum > 1 << 24
        {
            return Err("invalid camera request".into());
        }
        let (target, rule) = Adaptive::resolve(cap, target, minimum);
        let first = cap.min(rule.first_check());
        Ok(Self {
            cap,
            target,
            rule,
            exposure,
            first,
        })
    }

    pub fn check(self, end: u32) -> bool {
        end < self.cap && self.rule.is_check(end)
    }

    pub fn params(self) -> [f32; 2] {
        [self.rule.threshold, self.exposure]
    }

    pub fn summary(self, counts: impl Iterator<Item = u32>) -> Result<Value, String> {
        let mut histogram = vec![0u32; self.cap as usize + 1];
        let (mut lo, mut hi, mut work, mut pixels) = (self.cap, 0u32, 0u64, 0u32);
        for n in counts {
            // A pixel can be reactivated by a neighbour. The last interval
            // may be shorter than STEP for non-aligned sample caps.
            if n < self.first || n > self.cap || (n % STEP != 0 && n % STEP != self.cap % STEP) {
                return Err(format!("invalid adaptive path count {n} for {self:?}"));
            }
            histogram[n as usize] += 1;
            lo = lo.min(n);
            hi = hi.max(n);
            work += u64::from(n);
            pixels += 1;
        }
        if pixels == 0 {
            return Err("empty camera film".into());
        }
        Ok(
            json!({"cap":self.cap,"target":self.target,"minimum":self.rule.min_samples,
              "pilot":self.first,"step":STEP,"exposure":self.exposure,"min":lo,"max":hi,
              "mean":work as f64 / pixels as f64,"histogram":histogram}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cycles_sample_count_pass_boundaries() {
        for (minimum, first) in [
            (0, 80),
            (4, 16),
            (14, 16),
            (15, 32),
            (16, 32),
            (30, 32),
            (31, 48),
            (62, 64),
            (63, 80),
            (64, 80),
        ] {
            let p = Sampling::new(160, 0.01, minimum, 1.).unwrap();
            assert_eq!(p.first, first);
            assert!(p.check(first));
            assert!(!p.check(first - 1) && !p.check(first - 16) && !p.check(160));
        }
        assert_eq!(Sampling::new(8192, 0., 0, 1.).unwrap().first, 144);
        assert_eq!(Sampling::new(100, 0., 0, 1.).unwrap().rule.min_samples, 64);
        assert_eq!(Sampling::new(32, 1e-36, 0, 1.).unwrap().first, 32);
        assert!(Sampling::new(1, f32::NAN, 0, 1.).is_err());
        assert!(Sampling::new(0, 0.1, 1, 1.).is_err());
    }
    #[test]
    fn receipts_use_real_prefixes_including_a_short_final_batch() {
        let small = Sampling::new(32, 0.01, 0, 1.).unwrap();
        assert_eq!(small.first, 32);
        assert!(small.summary([16, 32].into_iter()).is_err());
        let p = Sampling::new(113, 0.01, 0, 1.).unwrap();
        let counts = p.summary([80, 96, 97, 113].into_iter()).unwrap();
        assert_eq!(counts["mean"], 96.5);
        assert!(p.summary([85].into_iter()).is_err());
    }
}
