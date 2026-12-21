"""Run the filter-only ABBA on the final image. No trace is dispatched with noisy guides."""
from edit20 import *
def capture(s):
    s=rep(s,'    let mut denoise_ms = Vec::new();','''    let mut denoise_ms = Vec::new();
    #[cfg(feature = "bench-linear")]
    let mut filter_prior: Option<Vec<[f32; 3]>> = None;
    #[cfg(feature = "bench-linear")]
    let mut filters_abba: Vec<f64> = Vec::new();''')
    anchor='                .ok_or("failed to denoise film pass")?;'
    s=rep(s,anchor,anchor+'''
                // Never launch a new trace after the second filter has been evaluated.
                #[cfg(feature = "bench-linear")]
                if offset == 0 && std::env::var("NB_COMPARE_FILTERS").as_deref() == Ok("1") {
                    if runs != 3 || !with_guides || noisy_guides || clean_ao.is_some()
                        || neoblender_ir::envvar::var("OIDN_QUALITY").as_deref() != Ok("high")
                        || neoblender_ir::envvar::var("OIDN_PREFILTER").as_deref() != Ok("none")
                        || device != "metal" {
                        return Err("unsafe filter probe layout".into());
                    }
                    if i + 2 == runs {
                        filter_prior = Some(rgb.clone());
                    } else if i + 1 == runs {
                        if filter_prior.take().as_deref() != Some(rgb.as_slice()) {
                            return Err("nonrepeatable filtered input".into());
                        }
                        let src = guided.as_deref().unwrap_or(&color);
                        let (alb, nrm) = aux.as_ref().ok_or("missing guides")?;
                        let mut last = None;
                        // Warm up B. A already ran. Time ABBA after both networks are warm.
                        for accurate in [false, true, false, false, true] {
                            let begin = std::time::Instant::now();
                            let (frame, dev) = crate::oidn::denoise_on_profile(
                                w as usize, h as usize, src, Some(alb), Some(nrm), spp, true, accurate,
                            ).ok_or("filter probe failed")?;
                            filters_abba.push(begin.elapsed().as_secs_f64() * 1e3);
                            if dev != "metal" || frame.len() != src.len() || !frame.iter().flatten().all(|n| n.is_finite()) {
                                return Err("invalid filter device or output".into());
                            }
                            if accurate {
                                if frame != rgb {
                                    return Err("accurate filter changed its result".into());
                                }
                            } else {
                                if last.as_ref().is_some_and(|prior| prior != &frame) {
                                    return Err("noisy filter changed its result".into());
                                }
                                last = Some(frame);
                            }
                        }
                        rgb = last.ok_or("no noisy filter output")?;
                    }
                }''')
    anchor='        report["noisy_guides"] = json!(noisy_guides);'
    return rep(s,anchor,anchor+'''
        #[cfg(feature = "bench-linear")]
        if !filters_abba.is_empty() {
            report["last_filter_probe_ms"] = json!(filters_abba);
        }''')

host='crates/neoblender-render/src/huge/instanced.rs'
bands='crates/neoblender-render/src/huge/instanced/bands.rs'
def stamp(s):
    anchor='                    let span = complete(&cb)?;'
    return rep(s,anchor,'''                    #[cfg(feature = "bench-linear")]
                    if std::env::var("NB_PROGRESS_BANDS").as_deref() == Ok("1") {
                        eprintln!("R20_BEGIN {} {} {} {} {} {}", i, pass, phase, first_row, height, std::process::id());
                    }
                    let span = complete(&cb)?;
                    #[cfg(feature = "bench-linear")]
                    if std::env::var("NB_PROGRESS_BANDS").as_deref() == Ok("1") {
                        eprintln!("R20_END {} {} {} {} {} {} {:.6}", i, pass, phase, first_row, height, std::process::id(), (span[1]-span[0])*1000.);
                    }''')
def compare(s):
    s=rep(s,'    capacity: u32,','    capacity: u32,\n    fixed: bool,')
    s=rep(s,'        Self { capacity, rows }','''        let fixed = cfg!(feature = "bench-linear")
            && std::env::var("NB_BOUNDED_STATIC").as_deref() == Ok("1");
        // Three quarters of the old 1M limit. Never issue the old failing fixed batch.
        let ceiling = ((3 << 18) / paths_per_row).clamp(1, capacity);
        Self { capacity: ceiling, rows: if fixed { ceiling } else { rows.min(ceiling) }, fixed }''')
    s=rep(s,'        if !gpu_ms.is_finite()','''        if self.fixed {
            // Drop out of the fixed arm before any more long commands.
            if gpu_ms > 105.0 {
                self.fixed = false;
                self.rows = (rows / 2).max(1);
                eprintln!("R20_SAFETY_BACKOFF");
            }
            return;
        }
        if !gpu_ms.is_finite()''')
    return s
edit('prior','boundedProbe',{host:lambda s:stamp(capture(s)),bands:compare})
edit('candidate','progress',{host:stamp})
