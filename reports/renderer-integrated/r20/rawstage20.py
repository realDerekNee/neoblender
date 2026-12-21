"""Isolate the noise diagnostic: save last primary film before OIDN and after reconstruction."""
from edit20 import *
def probe(s):
    mark='                // Each unlinked mapping is exactly one RGB frame. Its consumer'
    return rep(s,mark,"""                #[cfg(feature = "bench-linear")]
                if i + 1 == runs && offset == 0 && with_guides {
                    if let Some(dst) = std::env::var_os("NB_CAMERA_CHECK") {
                        let dir = std::path::Path::new(&dst);
                        for (name, values) in [("prior", &color), ("sent", &rgb)] {
                            if values.len() != (w * h) as usize || !values.iter().flatten().all(|n| n.is_finite()) {
                                return Err("invalid diagnostic film".to_string());
                            }
                            let bytes = unsafe {
                                std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values.as_slice()))
                            };
                            File::create_new(dir.join(format!("{name}.f32")))
                                .and_then(|mut file| file.write_all(bytes))
                                .map_err(|err| format!("{name}: {err}"))?;
                        }
                    }
                }
"""+mark)
edit('candidate','rawA',{'crates/neoblender-render/src/huge/instanced.rs':probe})
edit('density','rawD',{'crates/neoblender-render/src/huge/instanced.rs':probe})
