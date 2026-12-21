//! Camera work allocation only. No reference, previous frame or scene metadata.
use super::*;

pub(super) fn threshold() -> Result<Option<f32>> {
    let Ok(text) = std::env::var("NB_INSTANCED_NOISE") else {
        return Ok(None);
    };
    let value = text.parse::<f32>().map_err(|_| "invalid noise target")?;
    if !value.is_finite() || !(1.0e-6..=1.0).contains(&value) {
        return Err("invalid noise target".into());
    }
    Ok(Some(value))
}

pub(super) fn tile_count(w: u32, h: u32) -> usize {
    (w.div_ceil(8) * h.div_ceil(8)) as usize
}

pub(super) fn pilot(group: u32) -> u32 {
    4u32.div_ceil(group) * group
}

pub(super) fn summarize(w: u32, h: u32, cap: u32, group: u32, budgets: &[u32]) -> Result<(u32, Value)> {
    let stride = w.div_ceil(8);
    if budgets.len() != tile_count(w, h) {
        return Err("invalid sample map size".into());
    }
    let mut histogram = vec![0u32; cap as usize + 1];
    let mut work = 0u64;
    let mut peak = 0;
    let mut least = cap;
    for (i, &n) in budgets.iter().enumerate() {
        if n < pilot(group).min(cap) || n > cap || n % group != 0 {
            return Err("uninitialized or invalid sample budget".into());
        }
        let x = i as u32 % stride;
        let y = i as u32 / stride;
        let area = (w - 8 * x).min(8) * (h - 8 * y).min(8);
        histogram[n as usize] += area;
        work += u64::from(n) * u64::from(area);
        peak = peak.max(n);
        least = least.min(n);
    }
    Ok((
        peak,
        json!({"min":least, "max":peak, "mean":work as f64 / f64::from(w*h), "histogram":histogram}),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn partial_tiles_are_weighted_by_area() {
        let (peak, stats) = summarize(10, 9, 32, 4, &[4, 8, 12, 32]).unwrap();
        assert_eq!(peak, 32);
        assert_eq!(stats["histogram"][4], 64);
        assert_eq!(stats["histogram"][32], 2);
        assert_eq!(stats["mean"], 544.0 / 90.0);
        assert!(summarize(10, 9, 32, 4, &[4, 8, 12]).is_err());
        for n in [0, 2, 5, 36] {
            assert!(summarize(5, 5, 32, 4, &[n]).is_err());
        }
    }
}
