//! Integer oracle for the isolated v50 Metal sampler variant.
//! Run with rustc --edition=2021 --test -O bench/core/test_sobol_layout.rs -o target/check-layout
#[path = "../../crates/neoblender-render/src/sampler.rs"]
mod sampler;

#[test]
fn reversed_byte_planes_match_all_four_dimensions() {
    use sampler::{hash_combine, hash_u32, Sampler, SOBOL_BYTES};

    let mut table = Vec::<[u32; 4]>::with_capacity(1024);
    for b in 0..4 {
        for i in 0..256 {
            table.push(std::array::from_fn(|d| SOBOL_BYTES[d][b][i].reverse_bits()));
        }
    }
    let permute = |x: u32, key| {
        let mut y = x.wrapping_add(key);
        for multiplier in [0x6c50_b47c, 0xb82f_1e52, 0xc7af_e638, 0x8d22_f6e6] {
            y ^= y.wrapping_mul(multiplier);
        }
        y.reverse_bits()
    };
    for j in 0..65536u32 {
        let x = hash_u32(j) % 1280;
        let y = hash_u32(j ^ 0x91cb_1986) % 720;
        let frame = hash_u32(j ^ 709);
        let sample = match j {
            0..=8192 => j,
            8193 => u32::MAX,
            _ => hash_u32(j ^ 1901),
        };
        let pixel = hash_u32(hash_combine(
            hash_u32(x.wrapping_mul(0x8da6_b343) ^ y.wrapping_mul(0xd816_3841)),
            frame,
        ));
        let mut cpu = Sampler::new(x, y, frame, sample);
        for group in 0..18 {
            if group == 5 || group == 11 {
                let _ = cpu.next1();
                continue;
            }
            let seed = hash_u32(hash_combine(pixel, group));
            let idx = permute(sample.reverse_bits(), seed).to_le_bytes();
            let orig = cpu.next4();
            for d in 0..4 {
                let r = table[idx[0] as usize][d]
                    ^ table[256 + idx[1] as usize][d]
                    ^ table[512 + idx[2] as usize][d]
                    ^ table[768 + idx[3] as usize][d];
                let u = permute(r, hash_u32(hash_combine(seed, d as u32 + 1)));
                assert_eq!(orig[d].to_bits(), ((u >> 8) as f32 / 16_777_216.).to_bits());
            }
        }
    }
}
