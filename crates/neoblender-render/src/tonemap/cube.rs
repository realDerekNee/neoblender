//! Parsing is shared by the file loader and the optional in-memory table.
//! .cube files store the red coordinate fastest. Sampling uses blue fastest.

use super::AgxLut;

pub(super) const MAX_BYTES: usize = 64 << 20;
pub(super) const MAX_EDGE: usize = 129;

fn rgb(fields: &mut std::str::SplitWhitespace<'_>) -> Option<[f32; 3]> {
    let mut next = || fields.next()?.parse::<f32>().ok().filter(|x| x.is_finite());
    let values = [next()?, next()?, next()?];
    fields.next().is_none().then_some(values)
}

pub(super) fn parse(text: &str) -> Result<AgxLut, String> {
    if text.len() > MAX_BYTES {
        return Err("AgX table exceeds 64 MiB".into());
    }
    let mut n = 0;
    let mut data = Vec::new();
    let mut count = 0;
    for (line, raw) in text.trim_start_matches('\u{feff}').lines().enumerate() {
        let s = raw.split_once('#').map_or(raw, |(v, _)| v).trim();
        let mut parts = s.split_whitespace();
        let Some(first) = parts.next() else { continue };
        let bad = |message: &str| format!("AgX .cube line {}: {message}", line + 1);
        match first {
            "TITLE" => continue,
            "LUT_3D_SIZE" => {
                if n != 0 {
                    return Err(bad("duplicate LUT_3D_SIZE"));
                }
                n = parts
                    .next()
                    .and_then(|t| t.parse::<usize>().ok())
                    .filter(|k| (2..=MAX_EDGE).contains(k) && parts.next().is_none())
                    .ok_or_else(|| bad("expected one LUT_3D_SIZE between 2 and 129"))?;
                let entries = n * n * n;
                if entries * 5 > text.len() {
                    return Err(bad("file too short for this table size"));
                }
                data.try_reserve_exact(entries)
                    .map_err(|_| bad("table allocation failed"))?;
                data.resize(entries, [0.; 3]);
            }
            "DOMAIN_MIN" | "DOMAIN_MAX" => {
                let required = if first == "DOMAIN_MIN" { 0. } else { 1. };
                if rgb(&mut parts) != Some([required; 3]) {
                    return Err(bad("AgX requires a 0..1 input domain"));
                }
            }
            "LUT_3D_INPUT_RANGE" => {
                if parts.next().and_then(|t| t.parse::<f32>().ok()) != Some(0.)
                    || parts.next().and_then(|t| t.parse::<f32>().ok()) != Some(1.)
                    || parts.next().is_some()
                {
                    return Err(bad("AgX requires a 0..1 input domain"));
                }
            }
            _ => {
                if n == 0 || count == data.len() {
                    return Err(bad("unexpected data outside the 3D table"));
                }
                let value = rgb(&mut s.split_whitespace()).ok_or_else(|| bad("expected three finite RGB values"))?;
                let index = ((count % n) * n + count / n % n) * n + count / n / n;
                data[index] = value;
                count += 1;
            }
        }
    }
    if n == 0 || count != data.len() {
        return Err("missing or incomplete AgX .cube table".into());
    }
    Ok(AgxLut {
        n,
        data,
        profile: Default::default(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const CUBE: &str = "LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n";

    #[test]
    fn cube_layout_and_input_domain() {
        let header =
            "\u{feff}TITLE \"test\"\r\n# comment\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\nLUT_3D_INPUT_RANGE 0 1\n";
        let lut = parse(&format!("{header}{CUBE}# end")).unwrap();
        assert_eq!(lut.at(1, 0, 0), [1., 0., 0.]);
        assert_eq!(lut.at(0, 0, 1), [0., 0., 1.]);
        assert_eq!(lut.tetra([0.75, 0.5, 0.25]), [0.75, 0.5, 0.25]);
    }

    #[test]
    fn cube_rejects_invalid_sizes_counts_and_channels() {
        for size in ["0", "1", "130", "-1", "2 4", "4294967295", "18446744073709551615"] {
            assert!(parse(&CUBE.replace("SIZE 2", &format!("SIZE {size}"))).is_err());
        }
        for invalid in ["NaN 1 1", "0 0 inf", "1e200 1 0", "1 0", "1 1 1 1", "", "LUT_3D_SIZE 2"] {
            assert!(parse(&CUBE.replace("1 1 1", invalid)).is_err());
        }
        for invalid in ["LUT_1D_SIZE 2", "DOMAIN_MIN -1 0 0", "LUT_3D_INPUT_RANGE 0 10", "0 0 0"] {
            assert!(parse(&format!("{invalid}\n{CUBE}")).is_err());
        }
        assert!(parse(&format!("{CUBE}0 0 0\n")).is_err());
    }
}
