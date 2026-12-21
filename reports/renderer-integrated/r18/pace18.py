from edit18 import *
def msl(s):
    s=rep(s,'lights,pad0,pad1;','lights,pad0,pad1,offset;')
    k='device const PendingLight *pending [[buffer(17)]],uint2 xy [[thread_position_in_grid]]){'
    s=rep(s,k,k+'\n    xy.y+=batch.offset;')
    s=rep(s,'    uint work_id=xy.y*batch.w+xy.x;', '''    // Primary and resolve offsets count rows including the per-pixel sample lanes.
    if(!batch.pad1)xy.y+=batch.offset;
    uint work_id=xy.y*batch.w+xy.x;''')
    return rep(s,'uint stage=batch.pad1,tid=work_id;', 'uint stage=batch.pad1,tid=work_id+(stage?batch.offset:0u);')
def rust(s):
    s=rep(s,'let mut timestamps = Vec::new();','''let mut timestamps = Vec::new();
    // Bound the ray work per command. Preserve pixel, sample, continuation and RNG indices.
    let limit = if wave || deferred { 262_144_u32 } else { 65_536_u32 };
    let bounded = !profile && u64::from(w) * u64::from(h) * u64::from(group) > u64::from(limit);
    let mut dispatch_count = 0_u64;
    let mut max_dispatch_ms = 0_f64;''')
    s=rep(s,'timestamps.push(json!([i, pass, phase, stage, name, ms]));','''dispatch_count += 1;
                        max_dispatch_ms = max_dispatch_ms.max(ms);
                        if split {
                            timestamps.push(json!([i, pass, phase, stage, name, ms]));
                        }''')
    s=rep(s,'let params = [w, h, sample, spp, seed, nlights, mode, stage as u32];','''let mut params = [w, h, sample, spp, seed, nlights, mode, stage as u32, 0];
                        // Every tile of the producer stage has completed before reading its
                        // shared counter. Sort the full queue once, then visit disjoint slices.
                        let extent = if stage == 0 {
                            if phase == 0 || reconstruct { h * group } else { h }
                        } else if bounded {
                            let counters = &continuations.as_ref().unwrap().0;
                            let live = unsafe { counters.contents().as_ptr().cast::<u32>().add(stage).read() };
                            if live > w * h * group {
                                return Err("invalid continuation count".into());
                            }
                            if live == 0 { break; }
                            live
                        } else {
                            1 // GPU indirect dispatch
                        };
                        let step = if !bounded { extent } else if stage > 0 { limit } else { (limit / w).max(1) };''')
    s=rep(s,'let params = [w, h, sample, spp, seed, nlights, 0, 0];','let params = [w, h, sample, spp, seed, nlights, 0, 0, 0];')
    s=rep(s,'NonNull::from(&params).cast(), 32, 1','NonNull::from(&params).cast(), std::mem::size_of_val(&params), 1',4)
    i=s.index('                        let enc = cb.computeCommandEncoder().ok_or("encode")?;')
    j=s.index('\n                    }\n                    // Run once',i)
    b=s[i:j]
    b=rep(b,'''if stage > 0 {
                            let args''','''if stage > 0 && bounded {
                            enc.dispatchThreads_threadsPerThreadgroup(
                                MTLSize { width: chunk as usize, height: 1, depth: 1 },
                                MTLSize { width: 32, height: 1, depth: 1 },
                            );
                        } else if stage > 0 {
                            let args''')
    b=rep(b,'''height: if phase == 0 || reconstruct {
                                        (h * group) as usize
                                    } else {
                                        h as usize
                                    },''','''height: chunk as usize,''')
    b=rep(b,'if split {','if split || bounded {')
    s=s[:i]+'''                        for first in (0..extent).step_by(step as usize) {
                            params[8] = first;
                            let chunk = step.min(extent - first);
'''+''.join(('    '+z if z.strip() else z)+'\n' for z in b.splitlines())+'                        }'+s[j:]
    s=rep(s,'                    let span = complete(&cb)?;\n                    let ms =', '''                    if bounded && !(phase == usize::from(deferred) && reconstruct) && fold.is_none() {
                        return Ok(subtotal);
                    }
                    let span = complete(&cb)?;
                    let ms =''')
    a=s.index('    let mut report = json!({"geometry_wait_ms"')
    j=s.index('\n',a)
    s=s[:j]+'\n    report["bounded"] = json!(bounded);\n    report["tile_count"] = json!(dispatch_count);\n    report["max_tile_ms"] = json!(max_dispatch_ms);'+s[j:]
    return s
g='crates/neoblender-render/src/huge/instanced.'
for a,b in [('seeds','paced'),('aux','pacedAux')]:
    edit(a,b,{g+'rs':rust,g+'metal':msl})
