from edit19 import *
anchor='                if device != "metal" || rgb.len() != (w * h) as usize || !rgb.iter().flatten().all(|v| v.is_finite()) {'
hook=r'''                #[cfg(feature = "bench-linear")]
                if i + 1 == runs && offset == 0 && with_guides && !noisy_guides {
                    if let Some(dst) = std::env::var_os("NB_CAMERA_CHECK") {
                        let dir = std::path::Path::new(&dst);
                        let save = |name: &str, values: &[[f32; 3]]| -> Result<()> {
                            if values.len() != (w * h) as usize || !values.iter().flatten().all(|n| n.is_finite()) {
                                return Err("invalid diagnostic plane".to_string());
                            }
                            let data = unsafe {
                                std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
                            };
                            File::create_new(dir.join(format!("{name}.f32")))
                                .and_then(|mut file| file.write_all(data))
                                .map_err(|err| format!("{name}: {err}"))
                        };
                        let (a, n) = aux.as_ref().ok_or("camera check requires both guides")?;
                        save("prior", &color)?;
                        save("sent", &rgb)?;
                        for (name, alb, nrm) in [
                            ("guided", Some(a.as_slice()), Some(n.as_slice())),
                            ("noisy", Some(a.as_slice()), Some(n.as_slice())),
                            ("albedo", Some(a.as_slice()), None),
                            ("unguided", None, None),
                        ] {
                            let (filtered, kind) = crate::oidn::denoise_on_profile(
                                w as usize, h as usize, &color, alb, nrm, spp, true, name != "noisy",
                            ).ok_or("failed to run reference filter")?;
                            if kind != "metal" {
                                return Err("non-Metal camera filter".to_string());
                            }
                            save(name,&filtered)?;
                        }
                    }
                }
'''
for src,dst in (('candidate','probe'),('density','checked')):
    edit(src,dst,{'crates/neoblender-render/src/huge/instanced.rs':lambda before:rep(before,anchor,hook+anchor)})
