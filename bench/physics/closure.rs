// Appended only to disposable source copies by build.py. Strip the projected cosine.
pub fn physics_brdf(m: Material, a: f32, b: f32) -> [f32; 3] {
    let mi = MatInfo {
        m,
        emission: [0.; 3],
        transparency: 0.,
        bump: None,
        has_proc: false,
        maps: None,
    };
    let n = [0., 0., 1.];
    let wi = [a.sin(), 0., a.cos()];
    let wo = [b.sin(), 0., b.cos()];
    let c = build_closure(
        &mi,
        mi.m.base_color,
        mi.m.roughness,
        mi.m.metallic,
        [0.; 3],
        n,
        n,
        wi,
        false,
        0.,
        None,
    );
    eval_closure(&c, wi, wo).0.map(|x| x / wo[2])
}
