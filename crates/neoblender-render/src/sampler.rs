//! Owen-scrambled Sobol sampler (Burley 2020, "Practical Hash-based Owen Scrambling").
//!
//! Each call to [`Sampler::next4`] returns one 4D point of a per-pixel, per-dimension-group
//! scrambled Sobol sequence. Dimension groups are decorrelated by hashing the group index into
//! the scramble seed, so a path can draw as many 4D groups as it needs (camera, then 2 per bounce).

/// Sobol direction numbers for the first four dimensions (Joe & Kuo), generated at compile time.
const SOBOL_DIRS: [[u32; 32]; 4] = build_directions();

const fn build_directions() -> [[u32; 32]; 4] {
    let mut d = [[0u32; 32]; 4];
    // dim 0: van der Corput
    let mut k = 0;
    while k < 32 {
        d[0][k] = 0x8000_0000u32 >> k;
        k += 1;
    }
    // dim 1: s=1, a=0, m=[1]
    d[1][0] = 1u32 << 31;
    k = 1;
    while k < 32 {
        d[1][k] = d[1][k - 1] ^ (d[1][k - 1] >> 1);
        k += 1;
    }
    // dim 2: s=2, a=1, m=[1,3]
    d[2][0] = 1u32 << 31;
    d[2][1] = 3u32 << 30;
    k = 2;
    while k < 32 {
        d[2][k] = d[2][k - 1] ^ d[2][k - 2] ^ (d[2][k - 2] >> 2);
        k += 1;
    }
    // dim 3: s=3, a=1 (a1=0, a2=1), m=[1,3,1]
    d[3][0] = 1u32 << 31;
    d[3][1] = 3u32 << 30;
    d[3][2] = 1u32 << 29;
    k = 3;
    while k < 32 {
        d[3][k] = d[3][k - 2] ^ d[3][k - 3] ^ (d[3][k - 3] >> 3);
        k += 1;
    }
    d
}

/// Sobol is linear over GF(2): sobol(i) = XOR of the direction numbers of i's set bits. Splitting the
/// index into bytes gives 4 table lookups per dimension instead of a 32-step bit loop (the Owen-scrambled
/// index is a full 32-bit value, so the loop always ran 32 data-dependent iterations). 16 KB, fits L1.
pub(crate) const SOBOL_BYTES: [[[u32; 256]; 4]; 4] = build_byte_tables();

const fn build_byte_tables() -> [[[u32; 256]; 4]; 4] {
    let mut t = [[[0u32; 256]; 4]; 4];
    let mut d = 0;
    while d < 4 {
        let mut b = 0;
        while b < 4 {
            let mut v = 0;
            while v < 256 {
                let mut x = 0u32;
                let mut k = 0;
                while k < 8 {
                    if v & (1 << k) != 0 {
                        x ^= SOBOL_DIRS[d][b * 8 + k];
                    }
                    k += 1;
                }
                t[d][b][v] = x;
                v += 1;
            }
            b += 1;
        }
        d += 1;
    }
    t
}

#[inline]
fn sobol(index: u32, dim: usize) -> u32 {
    let t = &SOBOL_BYTES[dim];
    t[0][(index & 0xff) as usize]
        ^ t[1][((index >> 8) & 0xff) as usize]
        ^ t[2][((index >> 16) & 0xff) as usize]
        ^ t[3][(index >> 24) as usize]
}

#[cfg(test)]
fn sobol_reference(index: u32, dim: usize) -> u32 {
    let dirs = &SOBOL_DIRS[dim];
    let mut x = 0u32;
    let mut i = index;
    let mut bit = 0usize;
    while i != 0 {
        if i & 1 != 0 {
            x ^= dirs[bit];
        }
        i >>= 1;
        bit += 1;
    }
    x
}

#[inline]
fn laine_karras(mut x: u32, seed: u32) -> u32 {
    x = x.wrapping_add(seed);
    x ^= x.wrapping_mul(0x6c50_b47c);
    x ^= x.wrapping_mul(0xb82f_1e52);
    x ^= x.wrapping_mul(0xc7af_e638);
    x ^= x.wrapping_mul(0x8d22_f6e6);
    x
}

#[inline]
fn nested_uniform_scramble(x: u32, seed: u32) -> u32 {
    laine_karras(x.reverse_bits(), seed).reverse_bits()
}

#[inline]
pub fn hash_u32(mut x: u32) -> u32 {
    // lowbias32 (Chris Wellons)
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

#[inline]
pub fn hash_combine(seed: u32, v: u32) -> u32 {
    seed ^ (v
        .wrapping_add(0x9e37_79b9)
        .wrapping_add(seed << 6)
        .wrapping_add(seed >> 2))
}

const INV_2_32: f32 = 1.0 / 4_294_967_296.0;

#[inline]
fn to_unit(x: u32) -> f32 {
    // keep strictly below 1.0
    ((x >> 8) as f32 * (1.0 / 16_777_216.0)).min(0.999_999_94)
}

#[derive(Clone, Copy)]
pub struct Sampler {
    pixel_seed: u32,
    sample_index: u32,
    group: u32,
}

impl Sampler {
    #[inline]
    pub fn new(px: u32, py: u32, frame_seed: u32, sample_index: u32) -> Self {
        let pixel_seed = hash_u32(hash_combine(
            hash_u32(px.wrapping_mul(0x8da6_b343) ^ py.wrapping_mul(0xd816_3841)),
            frame_seed,
        ));
        Self {
            pixel_seed,
            sample_index,
            group: 0,
        }
    }

    /// Next 4D point of the Owen-scrambled Sobol sequence for this pixel/sample.
    #[inline]
    pub fn next4(&mut self) -> [f32; 4] {
        let seed = hash_u32(hash_combine(self.pixel_seed, self.group));
        self.group += 1;
        let idx = nested_uniform_scramble(self.sample_index, seed);
        let mut out = [0.0f32; 4];
        for (d, o) in out.iter_mut().enumerate() {
            let s = sobol(idx, d);
            let dseed = hash_u32(hash_combine(seed, d as u32 + 1));
            *o = to_unit(nested_uniform_scramble(s, dseed));
        }
        out
    }

    /// One extra 1D value (from its own group) for decisions like Russian roulette.
    #[inline]
    pub fn next1(&mut self) -> f32 {
        let seed = hash_u32(hash_combine(self.pixel_seed ^ 0xa511_e9b3, self.group));
        self.group += 1;
        let idx = nested_uniform_scramble(self.sample_index, seed);
        let _ = INV_2_32;
        to_unit(nested_uniform_scramble(
            idx.reverse_bits(),
            hash_u32(seed ^ 0x68e3_1da4),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caustic_flux_exchanges_are_balanced_at_subpixel_edges() {
        // Mirror studio_transfer with the actual 1024-knot filter. Test
        // the pointwise identity, which holds even for a discontinuity
        // inside the pixel. The sample count factor must be symmetric.
        let t = crate::pathtracer::filter_table();
        assert_eq!(t.len(), 1024);
        assert!(t.windows(2).all(|p| p[1] > p[0]));
        let width = |x: f32| {
            let mut j = 0;
            let mut step = 512;
            while step != 0 {
                if t[j + step] <= x {
                    j += step;
                }
                step >>= 1;
            }
            assert_eq!(j, t.partition_point(|v| *v <= x) - 1);
            t[j + 1] - t[j]
        };
        let mut exchanges = 0;
        for k in 0..65536 {
            let x = (k as f32 + 0.5) / 65536.;
            if x >= t[1023] || x - 1. < t[0] {
                continue;
            }
            let (a, b) = (width(x), width(x - 1.));
            let (l, r) = (a / (a + b), b / (a + b));
            let y = (k % 71) as f32 / 70.;
            for n in [16f32, 48., 512., 1536.] {
                let amount = |w: f32, u: f32, v: f32| w * (1. - 0.5 * y) * u.min(v) / u.max(v);
                let left = amount(l, n, 128.) / a;
                let right = amount(r, 128., n) / b;
                assert!((left - right).abs() <= 5e-7 * left.max(right));
            }
            let keep = 1. - l * (1. - 0.5 * y) - y * (1. - 0.5 * l);
            assert!((keep - (1. - l) * (1. - y)).abs() < 2e-7);
            exchanges += 1;
        }
        assert!(exchanges >= 60000);
    }

    #[test]
    fn caustic_packet_keeps_every_rank_and_half() {
        // Compare each shader slot to the old full 24-bit sort, including
        // different index prefixes, offsets, camera seeds and both halves.
        for digit in 1..16 {
            assert_ne!(sobol_reference(digit, 2) >> 28, 0);
        }
        for test in 0..4096u32 {
            let base = hash_u32(test) & !15;
            let seed = hash_u32(hash_combine(hash_u32(!test), 0));
            let zseed = hash_u32(hash_combine(seed, 3));
            let hi = nested_uniform_scramble(base, seed) & !15;
            let prefix = sobol(hi, 2);
            for parity in [0, 2] {
                let mut mask = 0u32;
                let mut cells = [u32::MAX; 16];
                let mut keys = [0u32; 8];
                for k in 0..8u32 {
                    let slot = (k & 1) | ((k & 6) << 1) | ((parity ^ (k >> 1)) & 2);
                    let idx = nested_uniform_scramble(base + slot, seed);
                    assert_eq!(idx & !15, hi);
                    let full = nested_uniform_scramble(sobol_reference(idx, 2), zseed);
                    keys[k as usize] = (full & !255) | slot;
                    let z = nested_uniform_scramble(prefix ^ SOBOL_BYTES[2][0][(idx & 15) as usize], zseed);
                    assert_eq!(z, full);
                    let cell = z >> 28;
                    cells[cell as usize] = slot;
                    mask |= 1 << cell;
                }
                assert_eq!(mask.count_ones(), 8);
                keys.sort_unstable();
                for (rank, &key) in keys.iter().enumerate() {
                    let (mut set, mut r, mut target) = (mask, rank as u32, 0usize);
                    for stride in [8, 4, 2, 1] {
                        let below = (set & ((1u32 << stride) - 1)).count_ones();
                        if r >= below {
                            target += stride;
                            set >>= stride;
                            r -= below;
                        }
                    }
                    assert_eq!(cells[target], key & 15);
                }
            }
        }
    }

    #[test]
    fn sobol_first_points_are_stratified() {
        // First 16 points of dims 0/1 must fall in distinct cells of a 4x4 grid (0,2)-sequence property.
        let mut cells = [false; 16];
        for i in 0..16u32 {
            let x = (sobol(i, 0) >> 30) as usize;
            let y = (sobol(i, 1) >> 30) as usize;
            assert!(!cells[y * 4 + x], "cell reused at i={i}");
            cells[y * 4 + x] = true;
        }
        // Scrambled points keep stratification
        let mut s_cells = [false; 16];
        for i in 0..16u32 {
            let mut s = Sampler::new(3, 7, 1, i);
            let p = s.next4();
            let x = (p[0] * 4.0) as usize;
            let y = (p[1] * 4.0) as usize;
            assert!(!s_cells[y * 4 + x], "scrambled cell reused at i={i}");
            s_cells[y * 4 + x] = true;
        }
    }

    #[test]
    fn byte_tables_match_bit_loop() {
        let mut x = 0x1234_5678u32;
        for _ in 0..20000 {
            x = hash_u32(x);
            for d in 0..4 {
                assert_eq!(sobol(x, d), sobol_reference(x, d));
            }
            assert_eq!(sobol(x, 0), x.reverse_bits());
        }
    }

    #[test]
    fn values_in_unit_interval() {
        for i in 0..1000u32 {
            let mut s = Sampler::new(i, i * 3, 9, i);
            for _ in 0..6 {
                for v in s.next4() {
                    assert!((0.0..1.0).contains(&v));
                }
                let r = s.next1();
                assert!((0.0..1.0).contains(&r));
            }
        }
    }
}
