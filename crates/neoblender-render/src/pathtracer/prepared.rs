//! Reuse a frozen still's geometry, decoded images and Metal buffers across sample budgets.
//! This deliberately stores no accumulated radiance or denoised frame.
use super::*;

fn strand_colors(
    roots: &[[f32; 2]],
    noise: [f32; 4],
    gradient: [[f32; 3]; 2],
    factors: [f32; 2],
    ramps: &[Vec<[f32; 3]>; 3],
) -> Result<Vec<[f32; 4]>, String> {
    let [scale, detail, rough, lac] = noise;
    let mut colors = gradient
        .iter()
        .flatten()
        .chain(factors.iter())
        .chain(ramps.iter().flatten().flatten());
    if !noise.iter().all(|v| v.is_finite())
        || !(0.0..=15.).contains(&detail)
        || !(0.0..=1.).contains(&rough)
        || !(0.0..=1000.).contains(&lac)
        || ramps.iter().any(|v| v.len() != 257)
        || !colors.all(|v| (0.0..=1.).contains(v))
        || roots.len() > (u32::MAX as usize - 259) / 2
    {
        return Err("invalid strand ramp, noise or gradient".into());
    }
    let mut rows = Vec::with_capacity(259 + 2 * roots.len());
    for ([r, g, b], f) in gradient.into_iter().zip(factors) {
        rows.push([r, g, b, f]);
    }
    rows.extend(ramps[0].iter().map(|&[r, g, b]| [r, g, b, 0.]));
    let sample = |table: &[[f32; 3]], v: f32| {
        let x = v.clamp(0., 1.) * 256.;
        let i = (x as usize).min(255);
        let t = x - i as f32;
        let mut rgb = [0.; 4];
        for k in 0..3 {
            rgb[k] = table[i][k] + t * (table[i + 1][k] - table[i][k]);
        }
        rgb
    };
    for &[u, v] in roots {
        let f = crate::cycles_tex::tex_noise_fac([u, v, 0.], scale, detail, rough, lac);
        if !f.is_finite() {
            return Err("non-finite strand noise".into());
        }
        rows.push(sample(&ramps[1], f));
        rows.push(sample(&ramps[2], v));
    }
    Ok(rows)
}

#[test]
fn strand_color_endpoints_and_root_lookup() {
    let roots = [[0., 0.], [0., 1.]];
    let mut tables = std::array::from_fn(|_| (0..=256).map(|i| [i as f32 / 256.; 3]).collect::<Vec<_>>());
    let build = |r: &[Vec<[f32; 3]>; 3]| strand_colors(&roots, [0.; 4], [[0.; 3], [1.; 3]], [0.4, 0.7], r);
    let rows = build(&tables).unwrap();
    assert_eq!(rows.len(), 263);
    assert_eq!(rows[0][3], 0.4);
    assert_eq!(rows[1][3], 0.7);
    assert_eq!(rows[258][0], 1.);
    assert_eq!(rows[259][0], 0.5);
    assert_eq!(rows[260][0], 0.);
    assert_eq!(rows[262][0], 1.);
    tables[1][0][1] = f32::NAN;
    assert!(build(&tables).is_err());
    tables[1].clear();
    assert!(build(&tables).is_err());
}

/// Optional rectangle roll and Emission -> Mix Shader ray-length falloff.
#[derive(Default, Clone, Copy)]
pub struct AreaProfile {
    /// Blender light's local X in world space, projected onto the plane of the emitter.
    pub axis: Option<[f32; 3]>,
    /// Distance where intensity reaches zero. Zero gives constant radiance.
    pub reach: f32,
    /// Interpolate the Mix factor with a fifth-degree smootherstep.
    pub smootherstep: bool,
    /// Constant Smooth input to Light Falloff -> Quadratic, in distance squared.
    pub falloff_smooth: f32,
    /// Disable occlusion for direct illumination from this light.
    pub no_shadow: bool,
    /// Exclude this rectangle from BSDF hits, sampling it only via NEE.
    pub no_mis: bool,
    /// Inclusive Cycles light depth. None keeps legacy snapshots unlimited.
    pub max_bounces: Option<u32>,
}

/// Optional scattering models on an evaluated mesh. Names must
/// identify a single surface type. These are not Cycles' full closures.
#[derive(Copy, Clone)]
pub enum ScatterProfile {
    /// RGB legacy radii in scene units and a [0,1] subsurface weight.
    RandomWalk { radius: [f32; 3], weight: f32 },
    /// Principled legacy walk with rough dielectric entry, smooth exit.
    RefractiveWalk { radius: [f32; 3], weight: f32 },
}

/// F1 Euclidean 3D distance in unscaled object coordinates.
/// Both roughness curves use slope * distance + offset.
#[derive(Copy, Clone)]
pub struct VoronoiSurface {
    pub world_to_local: [[f32; 4]; 3],
    pub scale: f32,
    pub bump_strength: f32,
    pub signed_distance: f32,
    pub roughness: [f32; 2],
    pub coat_roughness: [f32; 2],
    /// Layer Weight blend and multiplier. A zero multiplier leaves IOR unchanged.
    pub fresnel: [f32; 2],
}

/// Pixel reconstruction in the source camera. Width is specified in StillLimits.
#[derive(Default, Clone, Copy)]
pub enum StillFilter {
    #[default]
    BlackmanHarris,
    Gaussian,
    Box,
}

/// Blender per-lobe path limits, RGB-average clamp thresholds (zero disables)
/// and glossy filtering. Applied only on explicitly configured stills.
#[derive(Debug, Clone, Copy)]
pub struct StillLimits {
    pub bounces: [u32; 3],
    pub clamp: [f32; 2],
    pub blur_glossy: f32,
    /// Filter width relative to the ordinary 1.5 px setting.
    pub filter_scale: f32,
    /// Blender Fast GI Replace. Zero bounces leaves full GI enabled.
    pub ao_bounces: u32,
    pub ao_distance: f32,
}

/// Prepared Metal-only still. All scene inputs, including image pixels, are frozen at
/// construction. Recreate after any edit. Each call starts again from sample zero.
pub struct PreparedMetalStill<'a> {
    scene: &'a Scene,
    opts: PathTraceOptions,
    ctx: Ctx<'static>,
    camera: crate::metal_pt::Camera,
    buffers: crate::metal_pt::StillBuffers,
}

impl<'a> PreparedMetalStill<'a> {
    /// `shift` is the film center offset at unit distance (right/up).
    /// Pass one profile per source light, or an empty slice for ordinary IR lighting.
    pub fn new(
        scene: &'a Scene,
        frame: &EvaluatedFrame,
        opts: &PathTraceOptions,
        shift: [f32; 2],
        clip_start: f32,
        profiles: &[AreaProfile],
    ) -> Result<Self, String> {
        if opts.device.resolve() == RenderDevice::Cpu
            || opts.window.is_some()
            || scene.materials.values().any(|m| m.thickness.is_some())
        {
            return Err("prepared still requires a Metal-compatible full frame".into());
        }
        if !(profiles.is_empty() || profiles.len() == scene.lights.len()) || !shift.iter().all(|v| v.is_finite()) {
            return Err("invalid light profile count or lens shift".into());
        }
        let (mut ctx, cam, aperture, focus) = prepare_still(scene, frame, opts, false, true, |_, _| {});
        if crate::haze::wanted(scene, &cam, opts.width, opts.height) {
            return Err("camera-space haze or sun disc needs the ordinary renderer".into());
        }
        let mut buffers = crate::metal_pt::StillBuffers::default();
        let enabled = scene.lights.iter().zip(profiles).filter(|(l, _)| l.energy > 0.);
        for (light, (_, profile)) in ctx.lights.analytic.iter_mut().zip(enabled) {
            if !profile.reach.is_finite()
                || profile.reach < 0.
                || !profile.falloff_smooth.is_finite()
                || profile.falloff_smooth < 0.
            {
                return Err("invalid lamp range".into());
            }
            if let LightShape::Rect {
                ref mut u,
                ref mut v,
                n,
                ..
            } = light.shape
            {
                if let Some(x) = profile.axis {
                    let tangent = sub(x, scale(n, dot(x, n)));
                    if !len(tangent).is_finite() || len(tangent) < 1e-6 {
                        return Err("invalid area light axis".into());
                    }
                    *u = normalize(tangent);
                    *v = normalize(cross(neg(n), *u));
                }
            }
            buffers
                .lamp_flags
                .push((profile.no_shadow, profile.no_mis, profile.max_bounces));
            buffers.falloff.push([
                if profile.smootherstep {
                    -profile.reach
                } else {
                    profile.reach
                },
                profile.falloff_smooth,
            ]);
        }
        if !clip_start.is_finite() || clip_start < 0. {
            return Err("invalid clip plane".into());
        }
        buffers.film = [shift[0], shift[1], clip_start];
        let camera = crate::metal_pt::Camera {
            eye: cam.eye,
            fwd: cam.fwd,
            right: cam.right,
            up: cam.up,
            half_w: cam.half_w,
            half_h: cam.half_h,
            aperture,
            focus,
        };
        Ok(Self {
            scene,
            opts: opts.clone(),
            ctx,
            camera,
            buffers,
        })
    }

    /// Keep surfaces on camera and scattering rays, but skip their
    /// intersections when querying shadow visibility.
    pub fn without_shadows(mut self, names: &std::collections::BTreeSet<String>) -> Self {
        self.buffers.set_no_shadow(
            self.ctx
                .mats
                .iter()
                .enumerate()
                .filter_map(|(i, mi)| names.contains(&mi.m.name).then_some(i))
                .collect(),
        );
        self
    }

    /// Mix a Lambertian base with a constant-tint single-scatter GGX
    /// reflection using the same normal and an explicit layer fraction.
    pub fn with_fixed_gloss(mut self, mixes: &std::collections::BTreeMap<String, [f32; 4]>) -> Result<Self, String> {
        self.buffers.gloss_mix.clear();
        for (i, mi) in self.ctx.mats.iter().enumerate() {
            if let Some(&mix) = mixes.get(&mi.m.name) {
                if mi.has_proc
                    || mi.m.transmission > 0.
                    || mi.m.metallic > 0.
                    || mi.m.clearcoat > 0.
                    || !mix.iter().all(|x| x.is_finite() && *x >= 0.)
                    || mix[3] > 1.
                {
                    return Err("invalid constant gloss mix".into());
                }
                self.buffers.gloss_mix.push((i, mix));
            }
        }
        Ok(self)
    }

    /// Incoming-normal translucent mix and monochrome corner overlays on
    /// captured UV charts. The overlay factor occupies the second UV set.
    pub fn with_surface_inputs(
        mut self,
        mixes: &std::collections::BTreeMap<String, [f32; 4]>,
        overlay: &std::collections::BTreeSet<String>,
    ) -> Result<Self, String> {
        self.buffers.translucent.clear();
        self.buffers.overlay.clear();
        for (i, mi) in self.ctx.mats.iter().enumerate() {
            if overlay.contains(&mi.m.name) {
                self.buffers.overlay.push(i);
            }
            if let Some(&tint) = mixes.get(&mi.m.name) {
                if mi.has_proc
                    || mi.m.transmission > 0.
                    || mi.m.clearcoat > 0.
                    || mi.m.metallic > 0.
                    || !tint.iter().all(|x| x.is_finite() && *x >= 0.)
                    || tint[3] > 1.
                {
                    return Err("invalid translucent mix".into());
                }
                self.buffers.translucent.push((i, tint));
            }
        }
        Ok(self)
    }

    /// Bit zero marks a finite backface emitter, bits one and two
    /// enable camera visibility and shadow blocking respectively.
    pub fn with_sky_cards(mut self, visibility: &[u32]) -> Result<Self, String> {
        if !visibility.is_empty()
            && (visibility.len() != self.buffers.portals.len() || visibility.iter().any(|v| v & 1 == 0 || *v > 7))
        {
            return Err("invalid finite sky visibility".into());
        }
        self.buffers.card_visibility = visibility.to_vec();
        Ok(self)
    }

    /// Constant Principled sheen (linear tint, weight, roughness) on plain
    /// dielectrics, plus optional baked Specular IOR Level textures.
    pub fn with_fabric(
        mut self,
        layers: &std::collections::BTreeMap<String, [f32; 5]>,
        levels: &std::collections::BTreeMap<String, neoblender_ir::ImageMap>,
    ) -> Result<Self, String> {
        self.buffers.sheen.clear();
        self.buffers.spec_levels.clear();
        self.buffers.reset_maps();
        for (i, mi) in self.ctx.mats.iter().enumerate() {
            if let Some(&layer) = layers.get(&mi.m.name) {
                if mi.has_proc
                    || mi.m.transmission > 0.
                    || mi.m.metallic > 0.
                    || mi.m.clearcoat > 0.
                    || !layer.iter().all(|x| x.is_finite() && *x >= 0.)
                    || layer[3] > 1.
                    || layer[4] > 1.
                {
                    return Err(format!("invalid or incompatible sheen on {}", mi.m.name));
                }
                self.buffers.sheen.push((i, layer));
            }
            if let Some(map) = levels.get(&mi.m.name) {
                let level = crate::textures::LoadedMap::load(map)
                    .ok_or_else(|| format!("missing specular level on {}", mi.m.name))?;
                self.buffers.spec_levels.insert(i, level);
            }
        }
        Ok(self)
    }

    /// Attach an explicit approximation before tracing. Preserve the ordinary
    /// renderer's exact material layout and behavior for all untagged surfaces.
    pub fn with_scattering(
        mut self,
        profiles: &std::collections::BTreeMap<String, ScatterProfile>,
    ) -> Result<Self, String> {
        self.buffers.scatter.clear();
        for (i, mi) in self.ctx.mats.iter().enumerate() {
            if let Some(&profile) = profiles.get(&mi.m.name) {
                if mi.has_proc || mi.m.transmission > 0. || mi.m.metallic > 0. {
                    return Err("scattering requires a nonprocedural dielectric".into());
                }
                let (ScatterProfile::RandomWalk { radius, weight } | ScatterProfile::RefractiveWalk { radius, weight }) =
                    profile;
                if !(0.0..=1.).contains(&weight) || radius.iter().any(|x| !x.is_finite() || *x < 0.) {
                    return Err("invalid scattering profile".into());
                }
                self.buffers.scatter.push((i, profile));
            }
        }
        Ok(self)
    }

    /// Add an opaque set of round linear fibers. Each strand has the same
    /// number of world-space control points (xyz, radius) and one root UV.
    /// Roughness is [radial roughness, variation].
    /// The second Metal AS slot must be free. No triangle proxy is needed.
    pub fn with_curves(
        self,
        name: &str,
        roughness: [f32; 2],
        points: Vec<[f32; 4]>,
        roots: Vec<[f32; 2]>,
    ) -> Result<Self, String> {
        self.with_curve_shape(name, roughness, points, roots, false)
    }

    /// Use ray-facing ribbons for Blender's RIBBONS shape. Keep the same
    /// physical radii and the Chiang closure for either intersection model.
    pub fn with_curve_shape(
        mut self,
        name: &str,
        roughness: [f32; 2],
        points: Vec<[f32; 4]>,
        roots: Vec<[f32; 2]>,
        ribbons: bool,
    ) -> Result<Self, String> {
        if roughness.iter().any(|x| !(0.0..=1.).contains(x))
            || self.buffers.curves.is_some()
            || roots.is_empty()
            || points.len() > u32::MAX as usize
            || points.len() % roots.len() != 0
            || points.len() / roots.len() < 2
            || roots.iter().flatten().any(|v| !v.is_finite())
            || points.iter().any(|v| v[3] < 0. || !v.iter().all(|f| f.is_finite()))
        {
            return Err("invalid curve geometry".into());
        }
        if self.ctx.tris.is_empty()
            || self
                .ctx
                .mats
                .iter()
                .any(|m| m.transparency > 0. || m.maps.as_ref().is_some_and(|a| a.has_alpha()))
        {
            return Err("curves require an opaque triangle scene".into());
        }
        let m = self.scene.materials.get(name).ok_or("missing curve material")?.clone();
        if m.alpha != 1.
            || m.emission_strength > 0. && m.emission != [0.; 3]
            || !matches!(m.procedural, ProceduralTex::None)
        {
            return Err("requires opaque non-emitting fibers".into());
        }
        let index = self.ctx.mats.len();
        self.ctx.mats.push(MatInfo {
            maps: m.maps.as_ref().map(LoadedMaps::load),
            m,
            emission: [0.; 3],
            transparency: 0.,
            bump: None,
            has_proc: false,
        });
        self.buffers.attach_curves(crate::metal_pt::CurveSet {
            cubic: false,
            ribbons,
            material: index as u32,
            roughness,
            points,
            roots,
        });

        Ok(self)
    }

    /// Interpolate control points along each ribbon, clamping endpoint tangents
    /// to the strand's own keys. The logical segment numbering is unchanged.
    pub fn with_cubic_ribbons(mut self) -> Result<Self, String> {
        self.buffers.enable_cubic_ribbons()?;
        Ok(self)
    }

    /// Mix the intercept gradient with colors driven by noise and the root's V coordinate.
    /// Precompute the two root colors once, leaving the smooth length ramp to the shader.
    pub fn with_strand_colors(
        mut self,
        noise: [f32; 4],
        gradient: [[f32; 3]; 2],
        factors: [f32; 2],
        ramps: [Vec<[f32; 3]>; 3],
    ) -> Result<Self, String> {
        let curves = self.buffers.curves.as_ref().ok_or("missing curve set")?;
        self.buffers.strand_colors = strand_colors(&curves.roots, noise, gradient, factors, &ramps)?;
        Ok(self)
    }

    /// Principled Specular IOR Level driven by Layer Weight Fresnel times a scalar.
    pub fn with_layer_fresnel(mut self, layers: &std::collections::BTreeMap<String, [f32; 2]>) -> Result<Self, String> {
        self.buffers.fresnel.clear();
        for (i, mi) in self.ctx.mats.iter().enumerate() {
            if let Some(&[blend, gain]) = layers.get(&mi.m.name) {
                if mi.has_proc
                    || mi.m.transmission > 0.
                    || !(0.0..1.0).contains(&blend)
                    || !gain.is_finite()
                    || gain <= 0.
                {
                    return Err(format!("invalid layer Fresnel on {}", mi.m.name));
                }
                self.buffers.fresnel.push((i, [blend, gain]));
            }
        }
        Ok(self)
    }

    /// Legacy Hair BSDF uses a signed azimuthal width, separate from Principled Hair.
    pub fn with_legacy_hair(mut self, transmission: bool, offset: f32) -> Result<Self, String> {
        if self.buffers.curves.is_none() || !offset.is_finite() || offset.abs() > std::f32::consts::PI {
            return Err("invalid hair curve or offset".into());
        }
        self.buffers.legacy_hair = Some((transmission, offset));
        Ok(self)
    }

    /// Attach validated Blender surface programs to a prepared production still.
    pub fn with_material_nodes(
        mut self,
        root: &std::path::Path,
        snapshot: &serde_json::Value,
    ) -> Result<Self, String> {
        // The node exporter always writes both resource counts. A folded
        // graph still uses the exporter's light proposal, without a UV atlas.
        let descriptions = &snapshot["materials"];
        self.buffers.graph_export = snapshot["node_images"].is_u64() && snapshot["node_attributes"].is_u64();
        self.buffers.nodes.clear();
        self.buffers.node_images = Default::default();
        for (index, mi) in self.ctx.mats.iter().enumerate() {
            let desc = &descriptions[&mi.m.name];
            if desc.get("node_graph").is_some() {
                if mi.has_proc
                    || self.buffers.voronoi.iter().any(|(j, _)| *j == index)
                    || self.buffers.sheen.iter().any(|(j, _)| *j == index)
                {
                    return Err("conflicting surface programs".into());
                }
                let node = crate::material_nodes::Program::read(root, desc, &mut self.buffers.node_images)
                    .map_err(|e| format!("{}: {e}", mi.m.name))?;
                self.buffers.nodes.push((index, node));
            }
        }
        Ok(self)
    }

    /// Evaluate a spatial field at the actual intersection, including on meshes with no UVs.
    pub fn with_voronoi(mut self, fields: &std::collections::BTreeMap<String, VoronoiSurface>) -> Result<Self, String> {
        self.buffers.voronoi.clear();
        for (index, mi) in self.ctx.mats.iter().enumerate() {
            let Some(v) = fields.get(&mi.m.name) else { continue };
            let [x, y, z] = v.world_to_local;
            let rows = [
                x,
                y,
                z,
                [v.scale, v.bump_strength, v.signed_distance, v.fresnel[0]],
                [v.roughness[0], v.roughness[1], v.coat_roughness[0], v.coat_roughness[1]],
                [v.fresnel[1], 0., 0., 0.],
            ];
            if mi.has_proc || rows.iter().flatten().any(|x| !x.is_finite()) {
                return Err("invalid or conflicting Voronoi field".into());
            }
            self.buffers.voronoi.push((index, rows));
        }
        Ok(self)
    }

    /// Interpret the normal texture as height data or a normal/height pair.
    /// Parameters are strength, signed distance, displacement scale and mode
    /// (1 = Bump Normal multiplied by an image, 2 = scalar image offset,
    /// 3 = linear tangent-space XYZ with a companded displacement channel).
    /// Mode 4 evaluates two byte images and a multiplier at the hit. Slot
    /// order is base, AO (repeated detail), normal (linear modulation).
    /// The third parameter holds the uniform UV scale of the detail.
    pub fn with_height_fields(
        mut self,
        heights: &std::collections::BTreeMap<String, [f32; 4]>,
    ) -> Result<Self, String> {
        self.buffers.heights.clear();
        for (index, mi) in self.ctx.mats.iter().enumerate() {
            if let Some(&params) = heights.get(&mi.m.name) {
                if mi.has_proc
                    || mi.maps.as_ref().and_then(|m| m.normal.as_ref()).is_none()
                    || !params.iter().all(|v| v.is_finite())
                    || params[0] < 0.
                    || !matches!(params[3], 1.0 | 2.0 | 3.0 | 4.0 | 5.0)
                    || (params[3] == 5. && !mi.maps.as_ref().is_some_and(|m| m.base.is_some()))
                    || (params[3] == 4.
                        && (params[2] <= 0.
                            || !mi.maps.as_ref().is_some_and(|m| {
                                m.base.is_some()
                                    && m.ao.is_some()
                                    && (0.0..=1.).contains(&m.ao_strength)
                                    && (0.0..=2.).contains(&m.scale[0])
                            })))
                {
                    return Err(format!("invalid height field for {}", mi.m.name));
                }
                self.buffers.heights.push((index, params));
            }
        }
        Ok(self)
    }

    /// For Blender's original byte images, interpolate the encoded color
    /// and apply the sRGB transfer function once, before the linear mix.
    /// The input buffer must therefore be bound as raw data.
    pub fn with_encoded_bases(mut self, names: &std::collections::BTreeSet<String>) -> Result<Self, String> {
        self.buffers.encoded_bases.clear();
        for (index, mi) in self.ctx.mats.iter().enumerate() {
            if names.contains(&mi.m.name) {
                let base = mi.maps.as_ref().and_then(|m| m.base.as_ref());
                if mi.has_proc || !base.is_some_and(|m| !m.spec.srgb) {
                    return Err(format!("missing raw encoded base for {}", mi.m.name));
                }
                self.buffers.encoded_bases.push(index);
            }
        }
        Ok(self)
    }

    /// Two independent scalar textures followed by a neutral curve and a
    /// roughness ramp. Require raw bytes for both texture interpolations.
    pub fn with_two_scale_maps(
        mut self,
        tables: &std::collections::BTreeMap<String, Vec<[f32; 4]>>,
    ) -> Result<Self, String> {
        self.buffers.two_scales.clear();
        for (index, mi) in self.ctx.mats.iter().enumerate() {
            if let Some(table) = tables.get(&mi.m.name) {
                let rough = mi.maps.as_ref().and_then(|m| m.rough.as_ref());
                if !self.buffers.encoded_bases.contains(&index)
                    || !rough.is_some_and(|m| !m.spec.srgb)
                    || table.len() != 258
                    || table.iter().flatten().any(|&x| !(0.0..=1.000001).contains(&x))
                    || table[0][..3].iter().sum::<f32>() > 1.000001
                {
                    return Err(format!("invalid scalar texture maps for {}", mi.m.name));
                }
                self.buffers.two_scales.push((index, table.clone()));
            }
        }
        Ok(self)
    }

    /// Three affine rows map the hit to the unprojected Generated tangent.
    /// The fourth stores anisotropy and the cosine/sine of the socket rotation.
    pub fn with_generated_metals(
        mut self,
        frames: &std::collections::BTreeMap<String, [[f32; 4]; 4]>,
    ) -> Result<Self, String> {
        self.buffers.metal_frames.clear();
        for (index, mi) in self.ctx.mats.iter().enumerate() {
            if let Some(&frame) = frames.get(&mi.m.name) {
                let [strength, c, s, reserved] = frame[3];
                if mi.has_proc || mi.m.metallic != 1. || mi.m.transmission != 0.
                    || frame.iter().flatten().any(|v| !v.is_finite())
                    || strength <= 0. || strength > 1. || reserved != 0.
                    || (c * c + s * s - 1.).abs() > 1e-5
                {
                    return Err(format!("invalid Generated tangent for {}", mi.m.name));
                }
                self.buffers.metal_frames.push((index, frame));
            }
        }
        Ok(self)
    }

    /// Object-space transform, normalized 3-D fBM and Bump settings.
    pub fn with_noise_bumps(
        mut self,
        fields: &std::collections::BTreeMap<String, [[f32; 4]; 5]>,
    ) -> Result<Self, String> {
        self.buffers.noise_bumps.clear();
        for (index, mi) in self.ctx.mats.iter().enumerate() {
            if let Some(&rows) = fields.get(&mi.m.name) {
                if mi.has_proc || rows.iter().flatten().any(|v| !v.is_finite()) || rows[4][0] < 0. {
                    return Err(format!("invalid noise bump for {}", mi.m.name));
                }
                self.buffers.noise_bumps.push((index, rows));
            }
        }
        Ok(self)
    }

    /// Disable diffuse bump smoothing for the named tangent-space maps.
    /// The unperturbed surface still bounds reflection on both settings.
    pub fn with_hard_normal_boundaries(mut self, names: &std::collections::BTreeSet<String>) -> Self {
        self.buffers.set_hard_normal_boundaries(
            self.ctx
                .mats
                .iter()
                .enumerate()
                .filter_map(|(i, mi)| names.contains(&mi.m.name).then_some(i))
                .collect(),
        );
        self
    }

    /// Mark elliptic area emitters in enabled-light order. The axes in
    /// the input profile are diameters scaled by
    /// sqrt(pi/4). Missing metadata keeps old rectangles unchanged.
    pub fn with_area_ellipses(mut self, flags: &[bool]) -> Result<Self, String> {
        if !flags.is_empty() && flags.len() != self.ctx.lights.analytic.len() {
            return Err("area shape flags do not match enabled lights".into());
        }
        self.buffers.area_ellipses = flags.to_vec();
        Ok(self)
    }

    /// For subpixel displacement the averaged normal can approach zero.
    /// Treat the first moment of an isotropic chart as a cone inclination.
    /// Keep ordinary coherent maps, including seams and macro normals, intact.
    pub fn with_filtered_bump(mut self, names: &std::collections::BTreeSet<String>) -> Self {
        self.buffers.filtered.clear();
        for (i, mi) in self.ctx.mats.iter().enumerate() {
            if !names.contains(&mi.m.name) || mi.has_proc || mi.m.transmission > 0. || mi.m.metallic > 0. {
                continue;
            }
            if let Some(normal) = mi.maps.as_ref().and_then(|m| m.normal.as_ref()) {
                let [x, y, z] = normal.normal_moment();
                if z < 0.5 && x * x + y * y < 0.01 {
                    self.buffers.filtered.push((i, z.clamp(0., 1.)));
                }
            }
        }
        self
    }

    /// Recover the inclination of unresolved displacement at its original
    /// UV density. Never replace a resolved, directional tangent-space map.
    pub fn with_sheen_slopes(
        mut self,
        slopes: &std::collections::BTreeMap<String, neoblender_ir::ImageMap>,
    ) -> Result<Self, String> {
        for (i, cosine) in &mut self.buffers.filtered {
            let name = &self.ctx.mats[*i].m.name;
            if let Some(map) = slopes.get(name) {
                let normal = crate::textures::LoadedMap::load(map)
                    .ok_or_else(|| format!("missing slope distribution on {name}"))?;
                let [x, y, z] = normal.normal_moment();
                if z < 0.5 && x * x + y * y < 0.01 {
                    *cosine = z.clamp(0., 1.);
                }
            }
        }
        Ok(self)
    }

    /// Linear RGB ramps indexed by abs(dot(normal, incoming)).
    /// A glass group also has an achromatic transparent tint and GGX roughness.
    pub fn with_facing_ramps(
        mut self,
        ramps: &std::collections::BTreeMap<String, Vec<[f32; 4]>>,
        glass: &std::collections::BTreeMap<String, [f32; 2]>,
    ) -> Result<Self, String> {
        self.buffers.clear_ramps();
        for (i, m) in self.ctx.mats.iter().enumerate() {
            if let Some(table) = ramps.get(&m.m.name) {
                let pane = glass.get(&m.m.name).copied();
                if m.has_proc
                    || table.len() != 257
                    || table.iter().flatten().any(|x| !x.is_finite() || *x < 0.)
                    || pane.is_some_and(|v| {
                        m.m.transmission != 1.
                            || v.iter().any(|x| !(0.0..=1.0).contains(x))
                            || table.iter().any(|v| v[3] > 1.)
                    })
                {
                    return Err("invalid Facing table".into());
                }
                self.buffers.ramps.push((i, table.clone(), pane));
            } else if glass.contains_key(&m.m.name) {
                return Err("glass requires a Facing table".into());
            }
        }
        Ok(self)
    }

    /// Constant Mix Shader with a second Fresnel-modulated dielectric.
    pub fn with_dielectric_pairs(
        self,
        pairs: &std::collections::BTreeMap<String, [f32; 14]>,
    ) -> Result<Self, String> {
        let values = pairs
            .iter()
            .map(|(name, input)| {
                let mut v = [0.; 15];
                v[..14].copy_from_slice(input);
                (name.clone(), v)
            })
            .collect();
        self.with_principled_pairs(&values)
    }

    /// A textured substrate mixed with a second Principled shader. Entry 14
    /// is the second shader's constant metallic weight. Zero selects the
    /// existing dielectric-only pair, with the same five-lobe budget.
    pub fn with_principled_pairs(
        mut self,
        pairs: &std::collections::BTreeMap<String, [f32; 15]>,
    ) -> Result<Self, String> {
        self.buffers.pairs.clear();
        for (i, m) in self.ctx.mats.iter().enumerate() {
            if let Some(&v) = pairs.get(&m.m.name) {
                if m.has_proc
                    || m.m.transmission > 0.
                    || (m.m.metallic > 0. && v[14] == 0.)
                    || m.m.clearcoat > 0.
                    || v.iter().any(|&x| !x.is_finite() || x < 0.)
                    || (v[7] > 0. && v[12] > 0.)
                    || v[14] > 1.
                    || [v[3], v[4], v[6], v[7], v[8], v[12], v[13]].iter().any(|&x| x > 1.)
                {
                    return Err("invalid Principled mix".into());
                }
                self.buffers.pairs.push((i, v));
            }
        }
        Ok(self)
    }

    /// Object-space BOX coordinates for texture layers on a Principled pair.
    /// Rows 0..3 transform world points, 3..6 transform world normals.
    /// The normal transform excludes the texture's Mapping node.
    pub fn with_box_frames(
        mut self,
        frames: &std::collections::BTreeMap<String, [[f32; 4]; 6]>,
    ) -> Result<Self, String> {
        self.buffers.box_frames.clear();
        for (index, mi) in self.ctx.mats.iter().enumerate() {
            if let Some(&frame) = frames.get(&mi.m.name) {
                if frame.iter().flatten().any(|v| !v.is_finite())
                    || !(0.0..=1.0).contains(&frame[3][3])
                    || !self.buffers.pairs.iter().any(|&(id, _)| id == index)
                    || mi.maps.is_none()
                {
                    return Err(format!("invalid BOX inputs for {}", mi.m.name));
                }
                self.buffers.box_frames.push((index, frame));
            }
        }
        Ok(self)
    }

    /// A Glossy BSDF with its Normal input disconnected uses the surface
    /// normal even when the Diffuse BSDF in the same mix has a Bump node.
    pub fn with_smooth_gloss(mut self, names: &std::collections::BTreeSet<String>) -> Self {
        self.buffers.smooth_gloss = self
            .ctx
            .mats
            .iter()
            .enumerate()
            .filter_map(|(i, m)| names.contains(&m.m.name).then_some(i))
            .collect();
        self
    }

    /// A mix sharing the diffuse texture, or a Glossy cutout with
    /// premultiplied texels and a transparent second closure.
    pub fn with_textured_gloss(
        mut self,
        tinted: &std::collections::BTreeSet<String>,
        alpha: &std::collections::BTreeSet<String>,
    ) -> Self {
        self.buffers.tinted_gloss.clear();
        self.buffers.alpha_gloss.clear();
        for (i, mi) in self.ctx.mats.iter().enumerate() {
            if tinted.contains(&mi.m.name) {
                self.buffers.tinted_gloss.push(i);
            }
            if alpha.contains(&mi.m.name) {
                self.buffers.alpha_gloss.push(i);
            }
        }
        self
    }

    /// Plain Blender Glossy has a constant tint at grazing angles.
    pub fn with_glossy(mut self, names: &std::collections::BTreeSet<String>) -> Self {
        self.buffers.glossy = self
            .ctx
            .mats
            .iter()
            .enumerate()
            .filter_map(|(i, m)| names.contains(&m.m.name).then_some(i))
            .collect();
        self
    }

    /// Isotropic single-scatter Beckmann Glossy closures.
    pub fn with_beckmann(mut self, names: &std::collections::BTreeSet<String>) -> Self {
        self.buffers.beckmann = self
            .ctx
            .mats
            .iter()
            .enumerate()
            .filter_map(|(i, m)| names.contains(&m.m.name).then_some(i))
            .collect();
        self
    }

    /// Set the reconstruction profile independently of the filter width.
    pub fn with_pixel_filter(mut self, filter: StillFilter) -> Self {
        self.buffers.filter = filter;
        self
    }

    /// Set the source budget for transparent shader events on still paths.
    /// Omitted values preserve the older fixed limit. Zero disables crossings.
    pub fn with_transparent_bounces(mut self, count: Option<u32>) -> Self {
        self.buffers.transparent_bounces = count;
        self
    }

    /// Cycles Fast GI REPLACE multiplies only a terminal background hit by
    /// the world's AO factor. Old captures default to unit intensity.
    pub fn with_ao_factor(mut self, factor: f32) -> Result<Self, String> {
        if !factor.is_finite() || factor < 0. {
            return Err("invalid AO factor".into());
        }
        self.buffers.ao_factor = Some(factor);
        Ok(self)
    }

    /// Use the evaluated scene's path limits. Transparent surfaces tagged
    /// here participate in camera and glossy rays only, e.g. window reflections.
    pub fn with_limits(
        mut self,
        limits: StillLimits,
        camera_glossy: &std::collections::BTreeSet<String>,
    ) -> Result<Self, String> {
        if !limits.filter_scale.is_finite()
            || limits.filter_scale <= 0.
            || limits
                .clamp
                .into_iter()
                .chain([limits.blur_glossy, limits.ao_distance])
                .any(|x| !x.is_finite() || x < 0.)
        {
            return Err("invalid path settings".into());
        }
        // The general preview constructor floors the total at one. With
        // explicit scene limits, zero is a real direct-light-only render.
        // The kernel still evaluates emitter hits on the terminal ray.
        self.ctx.max_bounce = self.opts.max_bounces;
        self.buffers.limits = Some(limits);
        self.buffers.camera_glossy.clear();
        for (i, mi) in self.ctx.mats.iter().enumerate() {
            if camera_glossy.contains(&mi.m.name) {
                if mi.transparency <= 0. {
                    return Err("selective pane requires alpha transparency".into());
                }
                self.buffers.camera_glossy.push(i);
            }
        }
        Ok(self)
    }

    /// Importance sample the environment through openings. Each rectangle
    /// contains a center and two orthogonal full-length edge vectors.
    pub fn with_windows(mut self, portals: &[[[f32; 3]; 3]], camera_hdr: Option<&str>) -> Result<Self, String> {
        if self.buffers.limits.is_none() || portals.len() > 16 {
            return Err("window sampling needs explicit still settings and at most 16 portals".into());
        }
        for &[p, u, v] in portals {
            if !p.into_iter().chain(u).chain(v).all(f32::is_finite)
                || len(u) < 1.0e-6
                || len(v) < 1.0e-6
                || dot(normalize(u), normalize(v)).abs() > 1.0e-4
            {
                return Err("degenerate window".into());
            }
        }
        self.buffers.card_visibility.clear();
        self.buffers.portals = portals.to_vec();
        // Solid worlds ordinarily have no NEE entry. Give the portal estimator
        // a selectable slot, including a normalized large-light-count fallback.
        let ls = &mut self.ctx.lights;
        if !portals.is_empty() && ls.env_entry.is_none() && self.ctx.env.solid.is_some() && !self.ctx.env.is_black() {
            let index = ls.sel_pdf.len();
            ls.env_entry = Some(index);
            ls.env_irrad = self.ctx.env.power() * 0.25 * ENV_LOCAL_WEIGHT_SCALE;
            let fraction = if index == 0 { 1. } else { 0.5 };
            for v in &mut ls.sel_pdf {
                *v *= 1. - fraction;
            }
            for v in &mut ls.sel_cdf {
                *v *= 1. - fraction;
            }
            ls.sel_pdf.push(fraction);
            ls.sel_cdf.push(1.);
        }
        if let Some(path) = camera_hdr {
            let bg = self.ctx.env.solid.ok_or("camera HDR requires solid illumination")?;
            let mut config = self.scene.environment.clone();
            config.hdri_path = Some(path.into());
            config.strength = 1.;
            let mut pano = crate::envmap::EnvMap::from_environment(&config);
            if pano.solid.is_some() || pano.width < 2 {
                return Err("camera panorama could not be loaded".into());
            }
            // The existing solid environment still drives all light choices.
            pano.solid = Some(scale(bg, self.ctx.env.strength));
            pano.total = self.ctx.env.total;
            self.ctx.env = std::sync::Arc::new(pano);
        }
        Ok(self)
    }

    pub fn render(&mut self, samples: u32, seed: u64, denoise: bool) -> Result<(ImageBuffer, PathTraceStats), String> {
        self.render_region(samples, seed, denoise, None)
    }

    /// Reuse the film coordinates and camera of a full render. The result
    /// contains only the selected pixels. Denoisers see the region's edges.
    pub fn render_region(
        &mut self,
        samples: u32,
        seed: u64,
        denoise: bool,
        region: Option<PixelRect>,
    ) -> Result<(ImageBuffer, PathTraceStats), String> {
        let start = Instant::now();
        let opts = PathTraceOptions {
            samples,
            seed,
            denoise,
            ..self.opts.clone()
        };
        let win = Window::new(opts.width.max(1), opts.height.max(1), region);
        let spp = samples.max(1);
        let denoise = denoise && win.w >= 4 && win.h >= 4 && !denoise_disabled_by_env();
        // The preview network tends to erase detail on paths that travel
        // through multiple fibers or scatter beneath the first surface.
        let transmissive = self.buffers.curves.is_some()
            || !self.buffers.scatter.is_empty()
            || self.ctx.mats.iter().any(|m| m.m.transmission > 1e-4);
        let nn = denoise && pick_denoiser(true, spp, win.film_npx(), transmissive) == Denoiser::MetalNn;
        let g = crate::metal_pt::render(
            &self.ctx,
            &self.camera,
            win,
            spp,
            seed as u32 ^ (seed >> 32) as u32,
            nn,
            opts.denoise_scale,
            crate::adaptive::Adaptive::for_still(spp, denoise),
            None,
            Some(&mut self.buffers),
        )?;
        let pre = g.denoised.map(|hdr| PreDenoised {
            hdr,
            ms: g.denoise_ms,
            scale: g.denoise_scale,
        });
        let trace = start.elapsed().as_secs_f64() * 1000. - g.denoise_ms;
        let result = finish_render(
            &opts,
            win,
            spp,
            g.color,
            g.albedo,
            g.normal,
            pre,
            trace,
            "metal",
            transmissive,
            self.scene.environment.fog_box.as_ref(),
            g.volume_focus,
            self.scene.environment.bloom.as_ref(),
            None,
            None, // Prepared renders never join independent caustic films.
        );
        Ok(apply_still_look(self.scene, &opts, result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neoblender_ir::{Camera, EnvPreset, ImageMap, MaterialMaps, SceneObject, TriMesh};

    #[test]
    #[ignore = "run via bench/core/quiet.py on a Metal device"]
    fn prepared_textures_survive_eviction_and_clip_only_primary_rays() {
        let mut scene = Scene::new();
        scene.environment.preset = EnvPreset::Solid;
        scene.environment.strength = 0.;
        scene.cameras = vec![Camera {
            position: [0., 0., 0.],
            target: [0., 0., -1.],
            up: [0., 1., 0.],
            ..Default::default()
        }];
        for (name, depth, rgba) in [("red", -1., vec![255, 0, 0, 255]), ("green", -3., vec![0, 255, 0, 255])] {
            let id = name.to_string();
            let path = format!("mem:prepared-{id}");
            crate::register_image(&path, 1, 1, rgba).unwrap();
            let mut mat = Material::default();
            mat.name = name.to_string();
            mat.emission = [1.; 3];
            mat.emission_strength = 1.;
            mat.ior = 1.;
            mat.base_color = [0.; 3];
            mat.maps = Some(MaterialMaps {
                emissive: Some(ImageMap {
                    path,
                    transform: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
                    wrap_s: 1000,
                    wrap_t: 1000,
                    srgb: true,
                    flip_y: false,
                    channel: 0,
                    uv_set: 0,
                    nearest: false,
                }),
                ..Default::default()
            });
            scene.materials.insert(id.clone(), mat);
            scene.meshes.insert(
                id.clone(),
                TriMesh::new(
                    vec![[-10., -10., depth], [10., -10., depth], [0., 10., depth]],
                    vec![[0, 1, 2]],
                ),
            );
            scene.objects.insert(
                id.clone(),
                SceneObject {
                    id: id.clone(),
                    mesh_id: id.clone(),
                    material_id: id,
                    transform: Default::default(),
                    parent: None,
                    rig_attach: None,
                    visible: true,
                    collection: "test".into(),
                    tags: vec![],
                },
            );
        }
        let ev = EvaluatedFrame::default();
        let opts = PathTraceOptions {
            width: 16,
            view: crate::ViewTransform::Standard,
            height: 16,
            samples: 2,
            device: RenderDevice::Gpu,
            denoise: false,
            ..Default::default()
        };
        let mut front = PreparedMetalStill::new(&scene, &ev, &opts, [0.; 2], 0., &[]).unwrap();
        let mut back = PreparedMetalStill::new(&scene, &ev, &opts, [0.; 2], 2., &[]).unwrap();
        let regular = crate::render_pathtrace_gpu_only(&scene, &ev, &opts).unwrap().0;
        let red = front.render(2, opts.seed, false).unwrap().0;
        assert_eq!(red.rgba, regular.rgba);
        let rect = PixelRect { x: 3, y: 5, w: 7, h: 4 };
        let crop = front.render_region(2, opts.seed, false, Some(rect)).unwrap().0;
        assert_eq!(crop.rgba.len(), 4 * 7 * 4);
        for (row, actual) in crop.rgba.chunks_exact(7 * 4).enumerate() {
            let start = ((5 + row) * 16 + 3) * 4;
            assert_eq!(actual, &red.rgba[start..start + 7 * 4]);
        }
        let invalid = std::collections::BTreeMap::from([("red".into(), [1., 2.])]);
        assert!(PreparedMetalStill::new(&scene, &ev, &opts, [0.; 2], 0., &[])
            .unwrap()
            .with_layer_fresnel(&invalid)
            .is_err());
        // A missing normal texture may never turn into a device texture lookup.
        let no_field = std::collections::BTreeMap::from([("red".into(), [0.2, 1., 0.05, 2.])]);
        assert!(PreparedMetalStill::new(&scene, &ev, &opts, [0.; 2], 0., &[])
            .unwrap()
            .with_height_fields(&no_field)
            .is_err());
        assert!(red.rgba[0] > 100 && red.rgba[1] < 5);
        // A top layer attenuates emission even with zero environment.
        // With zero weight, the original textured frame must be recovered.
        let mut cloth = PreparedMetalStill::new(&scene, &ev, &opts, [0.; 2], 0., &[]).unwrap();
        let mut layers = std::collections::BTreeMap::from([("red".to_string(), [1.; 5])]);
        cloth = cloth.with_fabric(&layers, &Default::default()).unwrap();
        let attenuated = cloth.render(2, opts.seed, false).unwrap().0;
        assert!(attenuated.rgba[0] > 0 && attenuated.rgba[0] < red.rgba[0]);
        layers.get_mut("red").unwrap()[3] = 0.;
        cloth = cloth.with_fabric(&layers, &Default::default()).unwrap();
        assert_eq!(cloth.render(2, opts.seed, false).unwrap().0.rgba, red.rgba);
        layers.get_mut("red").unwrap()[4] = f32::NAN;
        assert!(cloth.with_fabric(&layers, &Default::default()).is_err());
        let green = back.render(2, opts.seed, false).unwrap().0;
        assert!(green.rgba[1] > 100 && green.rgba[0] < 5);
        // Pin all lookups at the midpoint between black and white, even
        // for a mesh with auto-generated texture coordinates.
        // Standard display maps the linear average to ~188, while filtering
        // bytes first must return the midpoint (~128). Check both paths.
        let mut textile = scene.clone();
        textile.meshes.get_mut("red").unwrap().uvs = vec![[0.5, 0.5]; 3];
        let surface = textile.materials.get_mut("red").unwrap();
        surface.base_color = [1.; 3];
        let maps = surface.maps.as_mut().unwrap();
        let mut image = maps.emissive.take().unwrap();
        image.path = "mem:prepared-byte-ramp".into();
        image.transform = [0., 0., 0., 0., 0., 0., 0.5, 0.5, 1.];
        crate::register_image(&image.path, 2, 1, vec![0, 0, 0, 255, 255, 255, 255, 255]).unwrap();
        maps.base_color = Some(image);
        maps.unlit = true;
        let names = std::collections::BTreeSet::from(["red".to_string()]);
        let mut linear = PreparedMetalStill::new(&textile, &ev, &opts, [0.; 2], 0., &[]).unwrap();
        let reference = linear.render(2, opts.seed, false).unwrap().0;
        assert!((185..=190).contains(&reference.rgba[0]), "{:?}", &reference.rgba[..4]);
        assert!(linear.with_encoded_bases(&names).is_err());
        let maps = textile.materials.get_mut("red").unwrap().maps.as_mut().unwrap();
        maps.base_color.as_mut().unwrap().srgb = false;
        let mut encoded = PreparedMetalStill::new(&textile, &ev, &opts, [0.; 2], 0., &[])
            .unwrap()
            .with_encoded_bases(&names)
            .unwrap();
        let filtered = encoded.render(2, opts.seed, false).unwrap().0;
        assert!((125..=130).contains(&filtered.rgba[0]), "{:?}", &filtered.rgba[..4]);
        let maps = textile.materials.get_mut("red").unwrap().maps.as_mut().unwrap();
        maps.roughness = maps.base_color.clone();
        let build_maps = || {
            PreparedMetalStill::new(&textile, &ev, &opts, [0.; 2], 0., &[])
                .unwrap()
                .with_encoded_bases(&names)
                .unwrap()
        };
        let mut table = vec![[0.25, 0.4, 0., 0.]; 258];
        table[0] = [0.3, 0.5, 0.1, 0.];
        let mut curves = std::collections::BTreeMap::from([("red".into(), table)]);
        let mapped = build_maps()
            .with_two_scale_maps(&curves)
            .unwrap()
            .render(2, opts.seed, false)
            .unwrap()
            .0;
        assert!((135..=139).contains(&mapped.rgba[0]), "{:?}", &mapped.rgba[..4]);
        curves.get_mut("red").unwrap().pop();
        assert!(build_maps().with_two_scale_maps(&curves).is_err());
        let box_frames = std::collections::BTreeMap::from([("red".into(), [[0.; 4]; 6])]);
        assert!(build_maps().with_box_frames(&box_frames).is_err());
        // Bump uses a world-to-object matrix, scattering a separate RGB profile.
        // Production graphs can attach both to the same Principled surface.
        let mut rows = [[0.; 4]; 5];
        for (i, row) in rows.iter_mut().enumerate().take(3) {
            row[i] = 1.;
        }
        rows[3] = [24., 2., 0.5, 2.];
        rows[4] = [0.12, 1., 0., 0.];
        let scatter = ScatterProfile::RandomWalk {
            radius: [0.01; 3],
            weight: 1.,
        };
        let mut noisy = PreparedMetalStill::new(&scene, &ev, &opts, [0.; 2], 0., &[])
            .unwrap()
            .with_noise_bumps(&std::collections::BTreeMap::from([("red".into(), rows)]))
            .unwrap()
            .with_scattering(&std::collections::BTreeMap::from([("red".into(), scatter)]))
            .unwrap();
        assert!(noisy.render(2, opts.seed, false).unwrap().0.rgba[0] > 0);
        // This emitter sums to 1 in RGB. The custom direct clamp bounds
        // that sum to 3 * .01, while the unmodified renderer remains red.
        let limits = StillLimits {
            bounces: [2, 3, 6],
            clamp: [0.01, 3.0],
            blur_glossy: 1.2,
            filter_scale: 1.,
            ao_bounces: 0,
            ao_distance: 0.,
        };
        let mut capped = PreparedMetalStill::new(&scene, &ev, &opts, [0.; 2], 0., &[])
            .unwrap()
            .with_limits(limits, &Default::default())
            .unwrap();
        let dim = capped.render(2, opts.seed, false).unwrap().0;
        assert!(dim.rgba[0] > 0 && dim.rgba[0] < 80 && dim.rgba[1] < 5);
        // A zero source limit must not be confused with the legacy default.
        let mut sheet = scene.clone();
        sheet.materials.get_mut("red").unwrap().alpha = 0.;
        let transparent = |budget| {
            PreparedMetalStill::new(&sheet, &ev, &opts, [0.; 2], 0., &[])
                .unwrap()
                .with_limits(limits, &Default::default())
                .unwrap()
                .with_transparent_bounces(budget)
                .render(2, opts.seed, false)
                .unwrap()
                .0
        };
        assert_eq!(transparent(Some(0)).rgba[1], 0);
        let once = transparent(Some(1));
        assert!(once.rgba[1] > 0);
        assert_eq!(transparent(None).rgba, once.rgba);
        assert!(capped
            .with_scattering(&std::collections::BTreeMap::from([(
                "red".into(),
                ScatterProfile::RandomWalk {
                    radius: [-1.; 3],
                    weight: 1.
                }
            )]))
            .is_err());
        // Changing only the radius or control points must invalidate the
        // curve AS even if the underlying triangles and their materials match.
        let mut hair_scene = scene.clone();
        let mut pigment = Material::default();
        pigment.name = "fiber".into();
        pigment.base_color = [0.; 3];
        hair_scene.materials.insert("fiber".into(), pigment);
        let curves = |x: f32, r: f32| {
            PreparedMetalStill::new(&hair_scene, &ev, &opts, [0.; 2], 0., &[])
                .unwrap()
                .with_curves(
                    "fiber",
                    [0.5, 0.],
                    vec![[x, -1., -0.5, r], [x, 1., -0.5, r]],
                    vec![[0.; 2]],
                )
        };
        assert!(curves(0., -1.).is_err());
        let mut opaque = curves(0., 0.1).unwrap();
        let occluded = opaque.render(2, opts.seed, false).unwrap().0;
        let center = 4 * (8 * 16 + 8);
        assert!(occluded.rgba[center] < red.rgba[center]);
        let mut ribbons = PreparedMetalStill::new(&hair_scene, &ev, &opts, [0.; 2], 0., &[])
            .unwrap()
            .with_curve_shape(
                "fiber",
                [0.5, 0.],
                vec![[0., -1., -0.5, 0.1], [0., 1., -0.5, 0.1]],
                vec![[0.; 2]],
                true,
            )
            .unwrap()
            .with_pixel_filter(StillFilter::Gaussian)
            .with_limits(limits, &Default::default())
            .unwrap();
        let strip = ribbons.render(2, opts.seed, false).unwrap().0;
        assert!(strip.rgba[center] < dim.rgba[center]);
        let clear = curves(3., 0.1).unwrap().render(2, opts.seed, false).unwrap().0;
        assert_eq!(clear.rgba, red.rgba);
        assert_eq!(occluded.rgba, opaque.render(2, opts.seed, false).unwrap().0.rgba);
        // The near plane hides this blocker from the primary ray. The
        // point lamp and camera are on the same side of the blocker.
        let mut fixture = scene.clone();
        fixture.lights = vec![neoblender_ir::Light {
            id: "lamp".into(),
            kind: neoblender_ir::LightKind::Point {
                position: [0., 0., 0.],
                radius: 0.,
            },
            energy: 80.,
            color: [1.; 3],
        }];
        for (name, mat) in &mut fixture.materials {
            mat.emission_strength = 0.;
            mat.maps = None;
            mat.base_color = if name == "green" { [0., 1., 0.] } else { [0.; 3] };
        }
        let setup = |skip| {
            PreparedMetalStill::new(
                &fixture,
                &ev,
                &opts,
                [0.; 2],
                2.,
                &[AreaProfile {
                    no_shadow: skip,
                    ..Default::default()
                }],
            )
            .unwrap()
            .with_limits(limits, &Default::default())
            .unwrap()
        };
        let mut block = setup(false);
        let dark = block.render(2, opts.seed, false).unwrap().0;
        assert!(dark.rgba[center + 1] < 5);
        let mut pass = block.without_shadows(&std::collections::BTreeSet::from(["red".into()]));
        let visible = pass.render(2, opts.seed, false).unwrap().0;
        assert!(visible.rgba[center + 1] > 30);
        let light_only = setup(true).render(2, opts.seed, false).unwrap().0;
        assert_eq!(visible.rgba, light_only.rgba);
        assert_eq!(
            dark.rgba,
            pass.without_shadows(&Default::default())
                .render(2, opts.seed, false)
                .unwrap()
                .0
                .rgba
        );
        assert!(setup(false)
            .with_fixed_gloss(&std::collections::BTreeMap::from([("green".into(), [1., 1., 1., 1.2])]))
            .is_err());
        // The same point lamp can illuminate the green receiver only if
        // its depth limit includes the transmission through the front pane.
        let mut through = fixture.clone();
        let glass = through.materials.get_mut("red").unwrap();
        glass.transmission = 1.;
        glass.roughness = 0.;
        glass.base_color = [1.; 3];
        glass.ior = 1.;
        let lamp = |max_bounces| {
            let profile = AreaProfile {
                max_bounces,
                no_shadow: true,
                ..Default::default()
            };
            PreparedMetalStill::new(&through, &ev, &opts, [0.; 2], 0., &[profile])
                .unwrap()
                .with_limits(limits, &Default::default())
                .unwrap()
                .render(2, opts.seed, false)
                .unwrap()
                .0
                .rgba[center + 1]
        };
        assert!(lamp(Some(0)) < 5);
        assert!(lamp(Some(1)) > 30);
        assert_eq!(lamp(None), lamp(Some(1)));
        let direct_only = PathTraceOptions { max_bounces: 0, ..opts.clone() };
        let profile = AreaProfile { no_shadow: true, ..Default::default() };
        let mut direct = PreparedMetalStill::new(&through, &ev, &direct_only, [0.; 2], 0., &[profile])
            .unwrap()
            .with_limits(limits, &Default::default())
            .unwrap();
        assert_eq!(direct.ctx.max_bounce, 0);
        assert!(direct.render(2, opts.seed, false).unwrap().0.rgba[center + 1] < 5);
        // A finite but inactive lamp depth must not disable disk MIS.
        // Keep the seed fixed so this checks the actual proposal, not
        // just whether two noisy means happen to agree.
        let mut disk = fixture.clone();
        disk.objects.remove("red");
        disk.lights[0].kind = neoblender_ir::LightKind::Point {
            position: [0., 0., -2.],
            radius: 0.8,
        };
        disk.lights[0].energy = 8.;
        let disk_image = |max_bounces, no_mis| {
            let profile = AreaProfile { max_bounces, no_mis, ..Default::default() };
            PreparedMetalStill::new(&disk, &ev, &opts, [0.; 2], 0., &[profile])
                .unwrap()
                .with_limits(limits, &Default::default())
                .unwrap()
                .render(2, opts.seed, false)
                .unwrap()
                .0
                .rgba
        };
        let unlimited = disk_image(None, false);
        assert_ne!(unlimited, disk_image(None, true));
        assert_eq!(unlimited, disk_image(Some(32), false));
        let mut other = scene.clone();
        other.objects.remove("red");
        let _ = crate::render_pathtrace_gpu_only(&other, &ev, &opts).unwrap();
        assert_eq!(red.rgba, front.render(2, opts.seed, false).unwrap().0.rgba);
    }
}
