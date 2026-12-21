"""A separate, instrumented serial path. Never reconstructed from display RGB."""
from edit18 import *
def insert(s):
    return rep(s,'    let mut emit = |index: usize, hdr: &[[f32; 3]]| -> Result<(), String> {',r'''    #[cfg(feature = "bench-linear")]
    let sensor = neoblender_ir::envvar::var_os("VIDEO_LINEAR_DIR");
    let mut emit = |index: usize, hdr: &[[f32; 3]]| -> Result<(), String> {
        #[cfg(feature = "bench-linear")]
        if let Some(dir) = &sensor {
            if hdr.len() != (w * h) as usize {
                return Err("incorrect sensor extent".into());
            }
            let path = std::path::Path::new(dir).join(format!("sensor-{index:03}.f32"));
            let mut bytes = Vec::with_capacity(hdr.len() * 12);
            for rgb in hdr {
                for value in rgb {
                    if !value.is_finite() {
                        return Err("non-finite temporal sensor".into());
                    }
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
            std::fs::File::create_new(&path).and_then(|mut file| file.write_all(&bytes))
                .map_err(|err| format!("serial sensor {index}: {err}"))?;
        }''')
edit('validated','sensor',{'crates/neoblender-render/src/video_temporal.rs':insert})
