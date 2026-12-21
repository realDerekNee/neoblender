from edit18 import *
def host(s):
    s=rep(s,'wave_rows(w, h, group, shadows.scattering || features.queries)\n    } else {','''wave_rows(w, h, group, shadows.scattering || features.queries)
    } else if !profile && !split {
        // One ray may run the entire path in a single kernel invocation.
        (65_536u32 / w / group).clamp(1, h)
    } else {''')
    s=rep(s,'let height = rows.min(h - first_row);','let height = if phase == 0 { rows.min(h - first_row) } else { h };')
    return rep(s,'let offset = if wave { first_row } else { mode };','let offset = if profile { mode } else { first_row };')
def gpu(s):
    return rep(s,'#if NB_WAVE\n    // Only the camera grid is band-local.', '#ifndef NB_REPLAY\n    // Only the camera grid is band-local.')
g='crates/neoblender-render/src/huge/instanced'
edit('hard','safeHard',{g+'.rs':host,g+'.metal':gpu})
