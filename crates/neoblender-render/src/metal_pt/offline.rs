//! Only substitute an embedded library for its exact source specialization.
//! Scene data, resources and function constants keep their usual lifetimes.
use super::*;

const FLAGS: &str = include_str!("still.defines");
const BASE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/still_base.metallib"));
const PACKED: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/still_packed.metallib"));
const SIMPLE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/still_simple.metallib"));
const LOBES: &str = "#define NB_PACKED_LOBES 1\n";
const DIFFUSE: &str = "#define NB_PACKED_LOBES 1\n#define NB_STILL_SIMPLE_DIFFUSE 1\n";

fn variant(extra: Option<&str>) -> Option<(&'static str, &'static [u8])> {
    match extra {
        None => Some(("base", BASE)),
        Some(LOBES) => Some(("packed", PACKED)),
        Some(DIFFUSE) => Some(("simple", SIMPLE)),
        _ => None,
    }
}

fn eligible(defines: &str, safe_math: bool) -> bool {
    !safe_math && defines == FLAGS
}

pub(super) fn load(
    dev: &ProtocolObject<dyn MTLDevice>,
    defines: &str,
    safe_math: bool,
    extra: Option<&str>,
) -> Option<Retained<ProtocolObject<dyn MTLLibrary>>> {
    let (label, bytes) = variant(extra)?;
    if !still_metallib_enabled() || !eligible(defines, safe_math) || bytes.is_empty() {
        if neoblender_ir::envvar::var_os("DEBUG").is_some() {
            let cause = if !still_metallib_enabled() {
                "forced"
            } else if !eligible(defines, safe_math) {
                "settings"
            } else {
                "unavailable"
            };
            eprintln!("nb: source still {label} cause={cause}");
        }
        return None;
    }
    let start = std::time::Instant::now();
    let data = dispatch2::DispatchData::from_static_bytes(bytes);
    let lib = dev.newLibraryWithData_error(&data);
    if neoblender_ir::envvar::var_os("DEBUG").is_some() {
        let ms = start.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "nb: embedded still {label} bytes={} ok={} ms={ms:.3}",
            bytes.len(),
            lib.is_ok()
        );
    }
    lib.ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_still_profile_tracks_the_default_layer_cache() {
        // When the product default changes, rebuild the baked variants
        // instead of silently falling back to source for every saved scene.
        let flag = SRC
            .split_once("#ifndef NB_LAYER_MEAN\n")
            .unwrap()
            .1
            .lines()
            .next()
            .unwrap();
        assert!(FLAGS.lines().any(|line| line == flag));
    }

    #[test]
    fn still_libraries_require_an_exact_match() {
        assert!(eligible(FLAGS, false));
        assert!(!eligible(FLAGS, true));
        for line in FLAGS.lines() {
            assert!(!eligible(&FLAGS.replace(line, ""), false));
        }
        assert!(!eligible(&format!("#define NB_PATH_LOG 1\n{FLAGS}"), false));
        assert!(!eligible(
            &FLAGS.replace("NB_SCENE_GLOSSY 4u", "NB_SCENE_GLOSSY 7u"),
            false
        ));
    }

    #[test]
    fn offline_sources_match_both_runtime_paths() {
        let base = include_str!(concat!(env!("OUT_DIR"), "/still_base.metal"));
        let packed = include_str!(concat!(env!("OUT_DIR"), "/still_packed.metal"));
        assert_eq!(base, generic_still_source(FLAGS));
        assert_eq!(
            packed,
            format!("{FLAGS}#define NB_STILL_EXTRAS 1\n#define NB_PACKED_LOBES 1\n{SRC}")
        );
        let simple = include_str!(concat!(env!("OUT_DIR"), "/still_simple.metal"));
        if SRC.contains("#ifdef NB_STILL_SIMPLE_DIFFUSE") {
            assert_eq!(simple, format!("{FLAGS}#define NB_STILL_EXTRAS 1\n{DIFFUSE}{SRC}"));
        } else {
            assert!(simple.is_empty() && SIMPLE.is_empty());
        }
        assert_eq!(variant(None).unwrap().0, "base");
        assert_eq!(variant(Some(LOBES)).unwrap().0, "packed");
        assert_eq!(variant(Some(DIFFUSE)).unwrap().0, "simple");
        assert_eq!(variant(Some(packed_still_flags(None))).unwrap().0, "simple");
        assert_eq!(variant(Some(packed_still_flags(Some("0")))).unwrap().0, "packed");
        assert!(variant(Some("")).is_none());
        assert!(variant(Some("#define NB_STILL_SIMPLE_DIFFUSE 1\n")).is_none());
        for bytes in [BASE, PACKED, SIMPLE] {
            assert!(bytes.is_empty() || bytes.starts_with(b"MTLB"));
        }
    }
}
