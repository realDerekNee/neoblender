//! Only substitute an embedded library for its exact source specialization.
//! Scene data, resources and function constants keep their usual lifetimes.
use super::*;

const FLAGS: &str = include_str!("still.defines");
const BASE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/still_base.metallib"));
const PACKED: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/still_packed.metallib"));

fn eligible(defines: &str, safe_math: bool) -> bool {
    !safe_math && defines == FLAGS
}

pub(super) fn load(
    dev: &ProtocolObject<dyn MTLDevice>,
    defines: &str,
    safe_math: bool,
    packed: bool,
) -> Option<Retained<ProtocolObject<dyn MTLLibrary>>> {
    let (label, bytes) = if packed { ("packed", PACKED) } else { ("base", BASE) };
    if !eligible(defines, safe_math) || bytes.is_empty() {
        return None;
    }
    let start = std::time::Instant::now();
    let data = dispatch2::DispatchData::from_static_bytes(bytes);
    let lib = dev.newLibraryWithData_error(&data);
    if neoblender_ir::envvar::var_os("DEBUG").is_some() {
        let ms = start.elapsed().as_secs_f64() * 1e3;
        eprintln!("nb: embedded still {label} bytes={} ok={} ms={ms:.3}", bytes.len(), lib.is_ok());
    }
    lib.ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn still_libraries_require_an_exact_match() {
        assert!(eligible(FLAGS, false));
        assert!(!eligible(FLAGS, true));
        for line in FLAGS.lines() {
            assert!(!eligible(&FLAGS.replace(line, ""), false));
        }
        assert!(!eligible(&format!("#define NB_PATH_LOG 1\n{FLAGS}"), false));
        assert!(!eligible(&FLAGS.replace("NB_SCENE_GLOSSY 4u", "NB_SCENE_GLOSSY 7u"), false));
    }

    #[test]
    fn offline_sources_match_both_runtime_paths() {
        let base = include_str!(concat!(env!("OUT_DIR"), "/still_base.metal"));
        let packed = include_str!(concat!(env!("OUT_DIR"), "/still_packed.metal"));
        assert_eq!(base, generic_still_source(FLAGS));
        assert_eq!(packed, format!("{FLAGS}#define NB_STILL_EXTRAS 1\n#define NB_PACKED_LOBES 1\n{SRC}"));
        for bytes in [BASE, PACKED] {
            assert!(bytes.is_empty() || bytes.starts_with(b"MTLB"));
        }
    }
}
