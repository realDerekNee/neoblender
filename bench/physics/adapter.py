"""Expose only matched transport settings on source snapshots predating the switches."""

def specialize(src):
    shader = (src/'metal_pt.metal').read_text()
    rust = (src/'metal_pt.rs').read_text()
    cpu = (src/'pathtracer.rs').read_text()
    if 'struct Transport {' in shader and 'Transport::resolve(scene)' in cpu:
        if not ('P.transport.direct' in shader and 'P.transport.indirect' in shader
                and 'P.transport.caustics' in shader and 'P.transport.inv_blur' in shader
                and 'transport: ctx.transport' in rust and 'transport: self.transport' in rust
                and 'ctx.transport.glossy' in cpu and 'ctx.transport.caustics' in cpu):
            raise ValueError('Incomplete scene transport mapping')
        return 'native-r7'
    required = ['MAX_DIFFUSE = 4;', 'MAX_TRANSMISSION = 12;',
                'MAX_TRANSPARENT = 8;', 'CLAMP_INDIRECT = 30.0f;', 'FILTER_GLOSSY = 1.0f;']
    if not all(x in shader for x in required) or 'FILTER_WIDTH: f32 = 3.0;' not in cpu:
        raise ValueError('Check the new renderer limits/filter before comparing to Cycles')
    if 'fn filter_glossy()' in cpu and 'LEGACY_TRANSPORT' in cpu:
        for token in ('MAX_GLOSSY = NB_RECIPROCAL ? 8u : 4u;', '#define NB_RECIPROCAL 1','#define NB_BLUR 0','#define NB_UNCLAMPED 1'):
            if token not in shader:
                raise ValueError('R6 precompiled defaults differ from the transport preset')
        if not (shader.count('!NB_UNCLAMPED && s > CLAMP_INDIRECT') == 2
                and shader.count('NB_BLUR && blur_pdf') +
                    shader.count('(NB_BLUR || (!NB_REF && P.limits.w)) && blur_pdf') +
                    shader.count('(NB_BLUR || (!NB_REF && P.limits.w)) && !sharp_caustics(P) && blur_pdf') +
                    shader.count('NB_BLUR && !sharp_caustics(P) && blur_pdf') == 2
                and shader.count('n_gloss > MAX_GLOSSY') +
                    shader.count('n_gloss > (P.limits.w ? P.limits.y : MAX_GLOSSY)') ==
                    shader.count('!NB_REF && st.n_gloss') +
                    shader.count('!NB_REF && n_gloss') == 2
                and all(x in rust for x in ('physics_reference()', 'physics_unclamped()',
                       'reciprocal_bsdf()', 'filter_glossy()', 'reflection_tables()'))):
            raise ValueError('Incomplete R6 transport mapping')
        return 'native-r6'
    if "MAX_GLOSSY = 4;" not in shader:
        raise ValueError("Unknown historical glossy cap")
    if 'fn physics_reference()' in cpu:
        if not (shader.count('!NB_UNCLAMPED && s > CLAMP_INDIRECT') == 2
                and shader.count('!NB_REF && blur_pdf') +
                    shader.count('!NB_REF && !sharp_caustics(P) && blur_pdf') == 2
                and shader.count('n_gloss > MAX_GLOSSY') +
                    shader.count('n_gloss > (P.limits.w ? P.limits.y : MAX_GLOSSY)') ==
                    shader.count('!NB_REF && st.n_gloss') +
                    shader.count('!NB_REF && n_gloss') == 2
                and 'physics_reference()' in rust and 'physics_unclamped()' in rust):
            raise ValueError('Partial native settings detected; review profile mapping')
        return 'native'
    # Only a configuration adapter. No material, lamp sampling, volumetric
    # transport, or bug fixes from the audit branch may leak into a target.
    if shader.count('if (s > CLAMP_INDIRECT)') != 2 or shader.count('blur_pdf < 1.0f ?') != 2:
        raise ValueError('Unknown clamp or filter wiring, refusing silent fallback')
    # Preserve the selected first-frame variant or expanded graph source.
    loaders = [arg for arg in ('SRC', 'source.as_deref().unwrap_or(SRC)', 'src')
               if rust.count('&NSString::from_str('+arg+')') == 1]
    if len(loaders)!=1 or rust.count('if PRECOMPILED_LIB.is_empty()')!=1:
        raise ValueError('Unknown source loader')
    if 'PHYSICS_REFERENCE' in rust or 'NB_REF' in shader:
        raise ValueError('Review partial reference implementation')
    # The production branch also has per-layer controls in the prepared API.
    # This driver uses the shared still API, but disable its secondary clamp too.
    rust = rust.replace('if PRECOMPILED_LIB.is_empty()', '''if std::env::var_os("NB_PHYSICS_REFERENCE").is_some()
        || std::env::var_os("NB_PHYSICS_UNCLAMPED").is_some() || PRECOMPILED_LIB.is_empty()''')
    rust = rust.replace('&NSString::from_str('+loaders[0]+')', '''&NSString::from_str(&{
            let reference = std::env::var("NB_PHYSICS_REFERENCE").as_deref() == Ok("1");
            let mut source = '''+loaders[0]+'''.to_owned();
            if reference || std::env::var("NB_PHYSICS_UNCLAMPED").as_deref() == Ok("1") {
                source = source.replace("if (s > CLAMP_INDIRECT)", "if (false)")
                    .replace("float limit = bounce>0 ? c.P->controls.y : c.P->controls.x;", "float limit = 0.f;")
                    .replace("CLAMP_INDIRECT = 30.0f;", "CLAMP_INDIRECT = 1.e30f;");
            }
            if reference {
                source = source.replace("blur_pdf < 1.0f ?", "false ?")
                    .replace("MAX_GLOSSY = 4;", "MAX_GLOSSY = 12;");
            }
            source
        })''')
    (src/'metal_pt.rs').write_text(rust)
    return 'settings-only'
