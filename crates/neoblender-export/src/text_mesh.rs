//! Bounded batches for the OBJ, 3MF and USDA encoders.
use std::io::Write;

const BLOCK: usize = 128 * 1024;

pub(crate) struct Rows<W> {
    dst: W,
    pending: Vec<u8>,
}

impl<W: Write> Rows<W> {
    pub fn new(dst: W) -> Self {
        Self {
            dst,
            pending: Vec::with_capacity(BLOCK + 256),
        }
    }

    /// Check on a row boundary so short writes and I/O errors can be
    /// handled once per block, outside of number formatting.
    #[inline]
    pub fn row(&mut self) -> std::io::Result<&mut Vec<u8>> {
        if self.pending.len() >= BLOCK {
            self.drain_pending()?;
        }
        Ok(&mut self.pending)
    }

    fn drain_pending(&mut self) -> std::io::Result<()> {
        self.dst.write_all(&self.pending)?;
        self.pending.clear();
        Ok(())
    }

    pub fn finish(mut self) -> std::io::Result<W> {
        self.drain_pending()?;
        Ok(self.dst)
    }
}

// Interleave ordinary headers and attributes with hot loops that format
// numbers directly into row(). Bypass the buffer for large source blocks.
impl<W: Write> Write for Rows<W> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if bytes.len() >= BLOCK {
            self.drain_pending()?;
            return self.dst.write(bytes);
        }
        self.row()?.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.drain_pending()?;
        self.dst.flush()
    }
}

const PAIRS: &[u8; 200] = b"0001020304050607080910111213141516171819\
                            2021222324252627282930313233343536373839\
                            4041424344454647484950515253545556575859\
                            6061626364656667686970717273747576777879\
                            8081828384858687888990919293949596979899";

/// Same text as Rust's {:.6}, including signed zero. Below 2^52 every
/// half integer is representable, so multiplication can only obscure a
/// rounding decision when its result is *on* a half. Delegate those (and
/// nonfinite or very large values) to the standard decimal formatter.
#[inline]
pub(crate) fn fixed6(buf: &mut Vec<u8>, value: f64) {
    let scaled = value.abs() * 1_000_000.0;
    let nearest = scaled.round_ties_even();
    if scaled < 4_503_599_627_370_496.0 && (nearest - scaled).abs() != 0.5 {
        if value.is_sign_negative() {
            buf.push(b'-');
        }
        let digits = nearest as u64;
        let whole = digits / 1_000_000;
        if whole < 10 {
            buf.push(b'0' + whole as u8);
        } else {
            buf.extend_from_slice(itoa::Buffer::new().format(whole).as_bytes());
        }
        let rest = (digits % 1_000_000) as usize;
        let a = 2 * (rest / 10_000);
        let b = 2 * (rest / 100 % 100);
        let c = 2 * (rest % 100);
        buf.extend_from_slice(&[
            b'.',
            PAIRS[a],
            PAIRS[a + 1],
            PAIRS[b],
            PAIRS[b + 1],
            PAIRS[c],
            PAIRS[c + 1],
        ]);
    } else {
        let _ = write!(buf, "{value:.6}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimal_matches_the_standard_formatter_around_ties_and_across_scales() {
        let mut out = Vec::new();
        let mut reference = Vec::new();
        let mut compare = |x: f64| {
            out.clear();
            fixed6(&mut out, x);
            reference.clear();
            write!(reference, "{x:.6}").unwrap();
            assert_eq!(out, reference, "x = {x:?}");
        };
        for x in [
            0.,
            0.0000005,
            0.0000015,
            0.0000025,
            1.0000005,
            1.0 / 128.0,
            9.9999995,
            1e9,
            4503599627.370496,
            f64::MIN_POSITIVE,
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
        ] {
            compare(x);
            compare(-x);
        }
        let mut s = 42u64;
        for _ in 0..20_000 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let t = ((s >> 13) as f64 + 0.5) / 1e6;
            for p in [t, ((s % 10000000) as f64 + 0.5) / 1e6] {
                compare(f64::from_bits(p.to_bits() - 1));
                compare(p);
                compare(f64::from_bits(p.to_bits() + 1));
            }
            compare(f64::from_bits(s));
            compare(s as i64 as f64 * 1e-18);
        }
    }

    #[test]
    fn short_writes_and_errors_are_not_lost_at_block_boundaries() {
        let mut dst = vec![0u8; BLOCK + 6];
        let mut rows = Rows::new(dst.as_mut_slice());
        rows.row().unwrap().resize(BLOCK, b'x');
        rows.row().unwrap().extend_from_slice(b"suffix");
        assert!(rows.finish().unwrap().is_empty());
        assert!(dst[..BLOCK].iter().all(|&b| b == b'x'));
        assert_eq!(&dst[BLOCK..], b"suffix");
        let mut rows = Rows::new(&mut dst[..21]);
        rows.row().unwrap().resize(BLOCK, b'y');
        assert!(rows.row().is_err());
        let mut rows = Rows::new(&mut dst[..2]);
        rows.row().unwrap().extend_from_slice(b"abc");
        assert!(rows.finish().is_err());
    }
}
