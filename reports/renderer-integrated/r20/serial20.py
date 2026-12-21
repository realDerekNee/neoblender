"""Optional non-wave scheduling guard. Keep full resolve, absolute sample addresses and original queues."""
from prepare20 import *
def host(s):
    s=rep(s,'    // Only adaptive waves can dispatch beyond a fully occupied queue', '''    let stripe = !wave && !split && !profile && noise_target.is_none()
        && std::env::var("NB_LIMIT_SERIAL").as_deref() == Ok("1");
    // Only adaptive waves can dispatch beyond a fully occupied queue''') if 'let split =' in s[:s.index('    // Only adaptive waves')] else rep(s,'    let mut timestamps = Vec::new();','''    let stripe = !wave && !split && !profile && noise_target.is_none()
        && std::env::var("NB_LIMIT_SERIAL").as_deref() == Ok("1");
    let mut timestamps = Vec::new();''')
    s=rep(s,'        let mut scheduler = wave.then(|| bands::Scheduler::for_frame(max_span, w * group));','''        // The serial shader can follow a path all the way through the scene.
        // Learn a safe camera band size again on each fresh frame.
        let span_limit = if stripe { (1_048_576 / w / group).clamp(1, h) } else { max_span };
        let mut scheduler = (wave || stripe).then(|| bands::Scheduler::for_frame(span_limit, w * group));''')
    s=rep(s,'                let wanted = scheduler','''                // The deferred pass consumes a complete film. Run it exactly once.
                let wanted = if phase == 1 { h } else { scheduler''')
    s=rep(s,'                    .map_or(dispatch_rows, |s| s.next_rows(dispatch_rows - first_row));','''                    .map_or(dispatch_rows, |s| s.next_rows(dispatch_rows - first_row)) };''')
    s=rep(s,'                        rows_per_band.push(height);\n                        scheduler.observe(height, measured);','''                        if phase == 0 {
                            rows_per_band.push(height);
                            scheduler.observe(height, measured);
                        }''')
    s=rep(s,'if wave && !split && !profile {','if (wave || stripe) && !split && !profile {',2)
    s=rep(s,'        report["wave_target_ms"] = json!(bands::TARGET_MS);','''        report["serial_scheduled"] = json!(stripe);
        report["deferred"] = json!(deferred);
        report["wave_target_ms"] = json!(bands::TARGET_MS);''')
    return s
def shader(s):
    return rep(s,'    if(!batch.pad1)xy.y+=batch.firstRow*NB_GROUP;\n#endif','''    if(!batch.pad1)xy.y+=batch.firstRow*NB_GROUP;
#else
    // Only the camera launch is local. Deferred resolve uses the entire film.
    xy.y+=batch.firstRow*NB_GROUP;
#endif''')
base='crates/neoblender-render/src/huge/instanced.'
edit('progress','serial',{base+'rs':host,base+'metal':shader})
