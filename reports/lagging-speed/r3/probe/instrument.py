"""In a scratch copy of the sparse checkout, attach pass counters without touching shipping source."""
from pathlib import Path
import sys,shutil
D=Path(__file__).resolve().parent
for p in sys.argv[1:]:
    root=Path(p)/'crates/neoblender-render/src'
    target=root/'metal_pt.rs'
    t=target.read_text()
    assert 'mod meter;' not in t
    def insert(old,new,n=1):
        global t
        assert t.count(old)>=n,old
        t=t.replace(old,new,n)
    insert("mod stable;",'mod stable;\n#[path = "meter.rs"]\nmod meter;')
    insert('let mut pass_labels = Vec::new();','meter::begin(&g.dev)?;\n    let mut pass_labels = Vec::new();')
    insert('    progress.collect_limits(&controls, offset)?;\n    if histogram','    meter::finish()?;\n    progress.collect_limits(&controls, offset)?;\n    if histogram')
    for label,stage in [('adaptive','adaptive'),('adaptive dilate','dilate'),('guide','guide'),('compute','resolve')]:
        insert(f'cb.computeCommandEncoder().ok_or("{label} encoder")?',f'meter::encoder(&cb, "{stage}")?',t.count('cb.computeCommandEncoder().ok_or("guide encoder")?') if stage=='guide' else 1)
    insert('let stage = ["queues", "intersect", "shade", "shadow", "exact"][$label];','let stage = ["queues", "intersect", "shade", "shadow", "exact"][$label];\n                            meter::tag(stage);')
    insert('.newComputePipelineStateWithFunction_error(&func)','.newComputePipelineStateWithFunction_error(&func)\n            .inspect(|p|meter::pso(name,p))',2)
    insert('let max_steps = params.transport.steps(', ''.join(f'meter::buffer("{name}", &{name});\n        ' for name in ['acc_c','acc_a','acc_n','b_tris','b_mats','b_p2t','b_triv','b_lights','wf.rays','wf.hits','wf.states','wf.outs','wf.q_a','wf.q_b','wf.q_exact','wf.shadows','wf.shadows_p','wf.ctrl'])+'let max_steps = params.transport.steps(')
    old='let mut cb = new_command()?;'
    insert(old,'eprintln!("LAB grid start={s0} width={w} rows={rows} spp={depth} lanes={lanes} packed={packed}");\n            '+old)
    ext='extras' if 'let extras = name' in t else 'false'
    a='fc.setConstantValue_type_atIndex(NonNull::from(&fog_mode).cast(), MTLDataType::UInt, 18);'
    insert(a,a+'''
            eprintln!("LAB constants {name} 0..18={ht},{hv},{hs},{textured},{raster},{adaptive},{lightmix},{grid},{source_query},{},{},{mesh_volume},{},{path_features},{mask},{transport},{},{:?},{fog_mode} extra={}",
                shade.fixed_lobes, shade.rect_entries, shade.projected, shade.animation_lights, (inline_mode()!=0).then_some(shade.inline_rays), '''+ext+''');''')
    old='// 3. Wavefront bounce loop (indirect dispatch, zero CPU sync)'
    insert(old,old+'\n            if s0==0 && first_row==0 {eprintln!("LAB threadgroups raygen={}x{} indirect=16,32 params={params_len}",tg8.width,tg8.height);}')
    insert('let bind_shading = |enc:', 'if s0==0 && first_row==0 {eprintln!("LAB wf_tg {}",wf_tg.width);}\n            let bind_shading = |enc:')
    insert('let stage_encoders = use_wf && !profile_passes && diagnostic.as_deref() == Some("encoders");','let stage_encoders = use_wf && !profile_passes && std::env::var_os("LAB_WHOLE").is_none();')
    insert('controls = ctrl.clone();','meter::buffer("ctrl", &ctrl);\n        controls = ctrl.clone();')
    insert('let enc = cb.computeCommandEncoder().ok_or("compute encoder")?;', 'let enc = meter::encoder(&cb, "fused")?;')
    insert('let rows = band.min(dispatch_rows - first);','let rows = band.min(dispatch_rows - first);\n                eprintln!("LAB grid start={} width={w} rows={rows} spp={} lanes={} packed={packed} tg={tg_w}x{tg_h} params={}",params.sample_start,params.sample_count,live,std::mem::size_of::<Params>());')
    anchor='enc.setBuffer_offset_atIndex(Some(b), 0, i);'
    pos=t.index('let enc = meter::encoder(&cb, "fused")?;')
    tail=t[pos:]
    assert tail.count(anchor)>=1
    tail=tail.replace(anchor,'if first==0 && params.sample_start==0 {meter::buffer(&format!("slot{i}"), b);} '+anchor,1)
    k='enc.setBuffer_offset_atIndex(Some(b), 0, 23 + i);'
    tail=tail.replace(k,'if first==0 && params.sample_start==0 {meter::buffer(&format!("slot{}",23+i), b);} '+k,1)
    k='enc.setBuffer_offset_atIndex(Some(&b_partners), 0, 30);'
    tail=tail.replace(k,'if first==0 && params.sample_start==0 {meter::buffer("slot30", &b_partners);} '+k,1)
    t=t[:pos]+tail
    insert('    meter::finish()?;', '    meter::finish()?;\n'+'    if let Some(root)=std::env::var_os("LAB_FILM") {\n        let root=std::path::PathBuf::from(root);\n        if let Some(ad)=&adaptive_gpu {\n            for (file,buf) in [("c.bin",&acc_c),("a.bin",&acc_a),("n.bin",&acc_n),("h.bin",&ad.half_sum)] {\n                if buf.storageMode()==MTLStorageMode::Shared && buf.length()>=npx*16 {\n                    let data=unsafe {std::slice::from_raw_parts(buf.contents().as_ptr().cast::<u8>(),npx*16)};\n                    std::fs::write(root.join(file),data).map_err(|e|e.to_string())?;\n                }\n            }\n        }\n    }\n')
    target.write_text(t)
    shutil.copy2(D/'meter.rs',root/'meter.rs')
