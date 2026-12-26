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

// A CPU sample consumes all four dimensions together. Fetch a single
// contiguous vector per byte, in the bit order used by laine_karras on
// either side of the Sobol lookup. GPU uploads keep their original layout.
const CPU_SOBOL: [[[u32; 4]; 256]; 4] = {
    let mut net = [[[0; 4]; 256]; 4];
    let mut b = 0;
    while b < 4 {
        let mut v = 0;
        while v < 256 {
            let mut d = 0;
            while d < 4 {
                net[b][v][d] = SOBOL_BYTES[d][3 - b][(v as u8).reverse_bits() as usize].reverse_bits();
                d += 1;
            }
            v += 1;
        }
        b += 1;
    }
    net
};

#[inline]
fn sobol4_reversed(reversed: u32) -> [u32; 4] {
    let [a, b, c, d] = reversed.to_le_bytes();
    let a = CPU_SOBOL[0][a as usize];
    let b = CPU_SOBOL[1][b as usize];
    let c = CPU_SOBOL[2][c as usize];
    let d = CPU_SOBOL[3][d as usize];
    std::array::from_fn(|i| a[i] ^ b[i] ^ c[i] ^ d[i])
}

#[cfg(test)]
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

#[cfg(test)]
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

#[inline]
fn to_unit(x: u32) -> f32 {
    // All 24-bit integers and the power-of-two scale are exact in f32.
    // The largest possible result is 1 - 2^-24.
    (x >> 8) as f32 * (1.0 / 16_777_216.0)
}

#[derive(Clone, Copy)]
pub struct Sampler {
    pixel_seed: u32,
    reversed_index: u32,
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
            reversed_index: sample_index.reverse_bits(),
            group: 0,
        }
    }

    /// Next 4D point of the Owen-scrambled Sobol sequence for this pixel/sample.
    #[inline]
    pub fn next4(&mut self) -> [f32; 4] {
        let seed = hash_u32(hash_combine(self.pixel_seed, self.group));
        self.group += 1;
        let point = sobol4_reversed(laine_karras(self.reversed_index, seed));
        std::array::from_fn(|d| {
            let dseed = hash_u32(hash_combine(seed, d as u32 + 1));
            to_unit(laine_karras(point[d], dseed).reverse_bits())
        })
    }

    /// One extra 1D value (from its own group) for decisions like Russian roulette.
    #[inline]
    pub fn next1(&mut self) -> f32 {
        let seed = hash_u32(hash_combine(self.pixel_seed ^ 0xa511_e9b3, self.group));
        self.group += 1;
        let idx = laine_karras(self.reversed_index, seed).reverse_bits();
        to_unit(laine_karras(idx, hash_u32(seed ^ 0x68e3_1da4)).reverse_bits())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
            for (d, lane) in sobol4_reversed(x.reverse_bits()).into_iter().enumerate() {
                assert_eq!(sobol(x, d), sobol_reference(x, d));
                assert_eq!(lane, sobol_reference(x, d).reverse_bits());
            }
            assert_eq!(sobol(x, 0), x.reverse_bits());
        }
    }

    #[test]
    fn mixed_draws_match_unpacked_owen_sequence() {
        assert_eq!(to_unit(u32::MAX), 0.999_999_94);
        for index in [0, 1, 255, 256, 0x1234_5678, 1 << 31, u32::MAX] {
            for frame in [0, 42, 0xdead_beef, u32::MAX] {
                let mut draw = Sampler::new(33, 79, frame, index);
                for group in 0..64 {
                    if group % 3 == 2 {
                        let seed = hash_u32(hash_combine(draw.pixel_seed ^ 0xa511_e9b3, group));
                        let idx = nested_uniform_scramble(index, seed);
                        let value = nested_uniform_scramble(idx.reverse_bits(), hash_u32(seed ^ 0x68e3_1da4));
                        assert_eq!(draw.next1(), to_unit(value));
                    } else {
                        let seed = hash_u32(hash_combine(draw.pixel_seed, group));
                        let idx = nested_uniform_scramble(index, seed);
                        let point = std::array::from_fn(|d| {
                            let ds = hash_u32(hash_combine(seed, d as u32 + 1));
                            to_unit(nested_uniform_scramble(sobol_reference(idx, d), ds))
                        });
                        assert_eq!(draw.next4(), point);
                    }
                }
            }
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
