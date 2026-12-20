//! Reuse a frozen still's geometry, decoded images and Metal buffers across sample budgets.
//! This deliberately stores no accumulated radiance or denoised frame.
use super::*;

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

/// Coarse leaves in the same order as the emitted triangles. The world
/// radius enters light selection, and coordinate magnitude determines
/// glass-contact tolerances. Neither needs a whole-scene scan after a move.
const LEAF: usize = 2048;
#[derive(Clone, Copy)]
struct Bounds([f32; 3], [f32; 3]);
impl Bounds {
    const EMPTY: Self = Self([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    fn merge(mut self, other: Self) -> Self {
        for i in 0..3 {
            self.0[i] = self.0[i].min(other.0[i]);
            self.1[i] = self.1[i].max(other.1[i]);
        }
        self
    }
    fn leaf(tris: &[PackedTri]) -> Self {
        tris.iter().fold(Self::EMPTY, |b, t| {
            let (lo, hi) = t.aabb();
            b.merge(Self(lo, hi))
        })
    }
    fn scene(leaves: &[Self]) -> Self {
        leaves.iter().copied().fold(Self::EMPTY, Self::merge)
    }
    fn radius(self) -> f32 {
        0.5 * len(sub(self.1, self.0)).max(1.)
    }
    fn scale(self) -> f32 {
        self.0.into_iter().chain(self.1).map(f32::abs).fold(1., f32::max)
    }
}

/// Prepared Metal-only still. Only explicit patches change frozen inputs.
/// Every render starts at sample zero, with no history or radiance reuse.
pub struct PreparedMetalStill<'a> {
    scene: &'a Scene,
    opts: PathTraceOptions,
    ctx: Ctx<'static>,
    camera: crate::metal_pt::Camera,
    buffers: crate::metal_pt::StillBuffers,
    leaves: Vec<Bounds>,
}

fn add_portal_entry(ls: &mut LightSet, env: &EnvMap) {
    if ls.env_entry.is_none() && env.solid.is_some() && !env.is_black() {
        let index = ls.sel_pdf.len();
        ls.env_entry = Some(index);
        ls.env_irrad = env.power() * 0.25 * ENV_LOCAL_WEIGHT_SCALE;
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
}

fn finite(t: &PackedTri) -> bool {
    [t.v0, t.e1, t.e2, t.n0, t.n1, t.n2, t.geo_n]
        .into_iter()
        .flatten()
        .all(f32::is_finite)
        && [t.uv0, t.uv1, t.uv2]
            .into_iter()
            .chain(t.extra_uv)
            .flatten()
            .all(f32::is_finite)
}

fn orient(light: &mut AnalyticLight, axis: Option<[f32; 3]>) -> Result<(), String> {
    if let LightShape::Rect {
        ref mut u,
        ref mut v,
        n,
        ..
    } = light.shape
    {
        if let Some(x) = axis {
            let tangent = sub(x, scale(n, dot(x, n)));
            if !len(tangent).is_finite() || len(tangent) < 1e-6 {
                return Err("invalid area light axis".into());
            }
            *u = normalize(tangent);
            *v = normalize(cross(neg(n), *u));
        }
    }
    Ok(())
}

/// A speculative one-use build. The final upload still checks every byte
/// of the reconstructed vertex stream before accepting this AS.
pub struct StagedPositions(crate::metal_pt::StillBuffers);

/// Owns exactly one ordered triangle stream, including any pending opaque
/// acceleration build. No global slot or lookup by scene name is involved.
pub struct StagedWorld {
    triangles: Vec<PackedTri>,
    ids: Vec<String>,
    material_count: usize,
    buffers: crate::metal_pt::StillBuffers,
}

impl StagedWorld {
    /// A hint may only eliminate work when all final opacity and transmission
    /// classes match, including the implicit default material at slot zero.
    pub fn upload(mut self, glass: Vec<bool>) -> Self {
        if glass.len() == self.material_count + 1 {
            self.buffers.prepack(&self.triangles, glass);
        }
        self
    }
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
        Self::from_input(scene, frame, opts, shift, clip_start, profiles, None)
    }

    /// Stage a complete world hint. The normal environment cache matches
    /// the final descriptor and file stamp again before drawing.
    pub fn prewarm_world(env: &neoblender_ir::Environment) -> Result<(), String> {
        let _ = tables();
        crate::metal_pt::prewarm_world(&cached_env_map(env))
    }

    /// Precompile a likely textured preview specialization during UV chart
    /// evaluation. A mismatch only causes a cache miss at actual dispatch.
    pub fn prewarm_tiled(alpha: bool, glass: bool, large: bool) -> Result<(), String> {
        crate::metal_pt::prewarm_tiled(alpha, glass, large)
    }

    /// Already evaluated world-space, authored-normal geometry. The material
    /// slots are in Scene order starting at one, as in flatten_scene_tris.
    /// Objects are consecutive, zero based and sorted by slot.
    pub fn from_world_triangles(
        scene: &'a Scene,
        opts: &PathTraceOptions,
        shift: [f32; 2],
        clip_start: f32,
        profiles: &[AreaProfile],
        triangles: Vec<PackedTri>,
        object_count: usize,
    ) -> Result<Self, String> {
        let world = Self::stage_world(triangles, object_count, scene.materials.len())?;
        Self::from_staged_world(scene, opts, shift, clip_start, profiles, world)
    }

    /// Validate and submit the immutable positions before the UV workers
    /// finish. Final material keys and block order are checked by the caller.
    pub fn stage_world(
        triangles: Vec<PackedTri>,
        object_count: usize,
        material_count: usize,
    ) -> Result<StagedWorld, String> {
        Self::stage_with_positions(triangles, object_count, material_count, None)
    }

    /// Submit the canonical positions while Blender still produces attributes.
    pub fn stage_positions(points: &[[[f32; 3]; 3]]) -> Result<StagedPositions, String> {
        if points.is_empty() || points.len() > 6_000_000 || points.par_iter().with_min_len(8192)
            .any(|p| p.iter().flatten().any(|v| !v.is_finite())) {
            return Err("invalid position stream".into());
        }
        let mut buffers = crate::metal_pt::StillBuffers::default();
        buffers.stage_positions(points)?;
        Ok(StagedPositions(buffers))
    }

    /// Bind complete ordered attributes to their provisional acceleration.
    pub fn stage_with_positions(
        triangles: Vec<PackedTri>,
        object_count: usize,
        material_count: usize,
        positions: Option<StagedPositions>,
    ) -> Result<StagedWorld, String> {
        if object_count > 6_000_000
            || triangles
                .par_windows(2)
                .with_min_len(16384)
                .any(|v| v[0].obj_idx > v[1].obj_idx)
            || triangles
                .par_iter()
                .with_min_len(16384)
                .any(|t| t.obj_idx as usize >= object_count || t.mat_idx as usize > material_count || !finite(t))
        {
            return Err("invalid packed input".into());
        }
        let ids = (0..object_count).map(|i| format!("block{i:06}")).collect();
        let mut buffers = positions.map(|p| p.0).unwrap_or_default();
        buffers.stage_first(&triangles)?;
        Ok(StagedWorld {
            triangles,
            ids,
            material_count,
            buffers,
        })
    }

    pub fn from_staged_world(
        scene: &'a Scene,
        opts: &PathTraceOptions,
        shift: [f32; 2],
        clip_start: f32,
        profiles: &[AreaProfile],
        world: StagedWorld,
    ) -> Result<Self, String> {
        if !scene.objects.is_empty() || scene.materials.len() != world.material_count {
            return Err("invalid packed input".into());
        }
        Self::from_input(
            scene,
            &EvaluatedFrame::default(),
            opts,
            shift,
            clip_start,
            profiles,
            Some(world),
        )
    }

    fn from_input(
        scene: &'a Scene,
        frame: &EvaluatedFrame,
        opts: &PathTraceOptions,
        shift: [f32; 2],
        clip_start: f32,
        profiles: &[AreaProfile],
        packed: Option<StagedWorld>,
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
        let direct = packed.is_some();
        let (mut buffers, packed) = match packed {
            Some(world) => (world.buffers, Some((world.triangles, world.ids))),
            None => (crate::metal_pt::StillBuffers::default(), None),
        };
        let (mut ctx, cam, aperture, focus) = prepare_still_input(scene, frame, opts, false, packed, |name, start| {
            if std::env::var_os("NB_FIRST_FRAME_TIMING").is_some() {
                let name = if name == "bvh" { "flatten" } else { name };
                eprintln!("NB_STAGE {name} {:.6}", start.elapsed().as_secs_f64() * 1000.);
            }
        });
        if crate::haze::wanted(scene, &cam, opts.width, opts.height) {
            return Err("camera-space haze or sun disc needs the ordinary renderer".into());
        }
        let enabled = scene.lights.iter().zip(profiles).filter(|(l, _)| l.energy > 0.);
        for (light, (_, profile)) in ctx.lights.analytic.iter_mut().zip(enabled) {
            if !profile.reach.is_finite()
                || profile.reach < 0.
                || !profile.falloff_smooth.is_finite()
                || profile.falloff_smooth < 0.
            {
                return Err("invalid lamp range".into());
            }
            orient(light, profile.axis)?;
            buffers.lamp_flags.push((profile.no_shadow, profile.no_mis));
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
        let leaves = if direct {
            ctx.tris.par_chunks(LEAF).map(Bounds::leaf).collect()
        } else {
            Vec::new()
        };
        Ok(Self {
            leaves,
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

    /// A constant mixture of diffuse and isotropic glossy reflection.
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
            ribbons,
            material: index as u32,
            roughness,
            points,
            roots,
        });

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

    /// For subpixel displacement the averaged normal can approach zero.
    /// Treat the first moment of an isotropic chart as a cone inclination.
    /// Keep ordinary coherent maps, including seams and macro normals, intact.
    pub fn with_filtered_bump(mut self, names: &std::collections::BTreeSet<String>) -> Self {
        self.refresh_bump(names);
        self
    }

    fn refresh_bump(&mut self, names: &std::collections::BTreeSet<String>) {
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
    }

    /// Replace registered image contents only. Keep UVs, texture transforms,
    /// material bindings and the acceleration structure resident.
    pub fn refresh_charts(
        &mut self,
        paths: &std::collections::BTreeSet<String>,
        filtered: &std::collections::BTreeSet<String>,
    ) -> Result<(), String> {
        use crate::textures::LoadedMap;
        let mut pending = Vec::new();
        let maps = self.ctx.mats.iter_mut().filter_map(|m| m.maps.as_mut()).flat_map(|m| {
            [
                &mut m.base,
                &mut m.rough,
                &mut m.metallic,
                &mut m.emission,
                &mut m.alpha,
                &mut m.normal,
                &mut m.ao,
            ]
            .into_iter()
            .filter_map(Option::as_mut)
        });
        for old in maps.chain(self.buffers.spec_levels.values_mut()) {
            if paths.contains(&old.spec.path) {
                let new = LoadedMap::load(&old.spec).ok_or("missing registered chart")?;
                pending.push((old, new));
            }
        }
        let mut uploads = std::collections::BTreeMap::new();
        for (old, new) in pending {
            uploads.insert(new.spec.path.clone(), new.clone());
            *old = new;
        }
        for map in uploads.values() {
            if let Err(e) = self.buffers.update_chart(map) {
                self.buffers.reset_maps();
                return Err(e);
            }
        }
        self.refresh_bump(filtered);
        Ok(())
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

    /// Transparent hits have their own budget independent of glossy transmission.
    /// Only active with explicit scene limits. Legacy captures default to eight.
    pub fn with_transparent_limit(mut self, bounces: u32) -> Self {
        self.buffers.transparent_limit = Some(bounces);
        self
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
        if !portals.is_empty() {
            add_portal_entry(&mut self.ctx.lights, &self.ctx.env);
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

    /// Patch only unlinked base color or roughness. Transmission, emitter
    /// classification, textures, closure layout and contact flags stay fixed.
    pub fn edit_surface(&mut self, name: &str, color: Option<[f32; 3]>, roughness: Option<f32>) -> Result<(), String> {
        let index = self
            .scene
            .materials
            .keys()
            .position(|k| k == name)
            .ok_or("unknown material")?
            + 1;
        let m = &mut self.ctx.mats[index].m;
        if color.is_none() && roughness.is_none()
            || color.is_some_and(|rgb| rgb.into_iter().any(|v| !v.is_finite() || v < 0.))
            || roughness.is_some_and(|v| !(0.0..=1.).contains(&v))
            || m.maps.as_ref().is_some_and(|maps| {
                (color.is_some() && maps.base_color.is_some()) || (roughness.is_some() && maps.roughness.is_some())
            })
            || self.buffers.curves.is_some()
            || self.buffers.voronoi.iter().any(|(i, _)| *i == index)
        {
            return Err("requires an untextured constant channel".into());
        }
        if let Some(rgb) = color {
            m.base_color = rgb;
        }
        if let Some(r) = roughness {
            m.roughness = r;
        }
        Ok(())
    }

    /// Replace an explicitly evaluated perspective camera, keeping the film size.
    pub fn edit_camera(&mut self, camera: neoblender_ir::Camera, shift: [f32; 2], near: f32) -> Result<(), String> {
        if camera.auto_frame.is_some() || !near.is_finite() || near < 0. || shift.iter().any(|v| !v.is_finite()) {
            return Err("expected a resolved camera".into());
        }
        let mut input = Scene::default();
        input.cameras = vec![camera];
        let aspect = self.opts.width.max(1) as f64 / self.opts.height.max(1) as f64;
        let (cam, aperture, focus) = still_camera(&input, &EvaluatedFrame::default(), aspect);
        if [cam.eye, cam.fwd, cam.up, cam.right]
            .into_iter()
            .flatten()
            .any(|v| !v.is_finite())
            || ![cam.half_w, cam.half_h, aperture, focus].iter().all(|v| v.is_finite())
            || len(cam.fwd) < 0.99
            || crate::haze::wanted(self.scene, &cam, self.opts.width, self.opts.height)
        {
            return Err("invalid camera or unsupported haze".into());
        }
        self.ctx.pixel_spread = 2. * cam.half_h / self.opts.height.max(1) as f32;
        self.ctx.camera_basis = Some((cam.fwd, cam.right, cam.up, cam.half_w, cam.half_h));
        self.camera = crate::metal_pt::Camera {
            eye: cam.eye,
            fwd: cam.fwd,
            right: cam.right,
            up: cam.up,
            half_w: cam.half_w,
            half_h: cam.half_h,
            aperture,
            focus,
        };
        self.buffers.film = [shift[0], shift[1], near];
        Ok(())
    }

    /// Analytic lamp pose only. With power, shape and beam unchanged, the
    /// selection probabilities and all mesh-emitter records remain identical.
    pub fn move_lamp(
        &mut self,
        index: usize,
        light: neoblender_ir::Light,
        axis: Option<[f32; 3]>,
    ) -> Result<(), String> {
        let original = self.scene.lights.get(index).ok_or("unknown lamp")?;
        let valid = |p: &[f64; 3]| p.iter().all(|x| (*x as f32).is_finite());
        let same = match (&original.kind, &light.kind) {
            (
                LightKind::Area { size: a, .. },
                LightKind::Area {
                    size: b,
                    position,
                    target,
                },
            ) => a == b && valid(position) && valid(target) && position != target,
            (LightKind::Point { radius: a, .. }, LightKind::Point { radius: b, position }) => a == b && valid(position),
            (
                LightKind::Spot {
                    spot_deg: a, blend: b, ..
                },
                LightKind::Spot {
                    spot_deg: c,
                    blend: d,
                    position,
                    target,
                },
            ) => a == c && b == d && valid(position) && valid(target) && position != target,
            _ => false,
        };
        if !same
            || light.id != original.id
            || light.color != original.color
            || light.energy != original.energy
            || light.energy <= 0.
        {
            return Err("lamp must have the same ID, power and shape".into());
        }
        let slot = self.scene.lights[..index].iter().filter(|l| l.energy > 0.).count();
        let mut input = Scene::default();
        input.lights = vec![light];
        let mut built = build_lights(&input, &[], 1., &[], &self.ctx.env);
        let mut lamp = built.analytic.pop().ok_or("invalid lamp")?;
        orient(&mut lamp, axis)?;
        self.ctx.lights.analytic[slot] = lamp;
        Ok(())
    }

    /// Replace consecutive, evaluated world-space blocks. UVs, primitive IDs
    /// and emitter membership must be stable. Nothing mutates on rejection.
    pub fn edit_world_blocks(&mut self, slots: std::ops::Range<usize>, updated: &[PackedTri]) -> Result<(), String> {
        self.patch_slots(slots, updated, false)
    }

    fn patch_slots(
        &mut self,
        slots: std::ops::Range<usize>,
        updated: &[PackedTri],
        replace_uv: bool,
    ) -> Result<(), String> {
        let tris = &mut self.ctx.tris;
        let start = tris.partition_point(|t| (t.obj_idx as usize) < slots.start);
        let end = tris.partition_point(|t| (t.obj_idx as usize) < slots.end);
        if self.leaves.is_empty()
            || slots.is_empty()
            || updated.is_empty()
            || end - start != updated.len()
            || self.buffers.curves.is_some()
            || tris[start..end].iter().zip(updated).any(|(a, b)| {
                a.obj_idx != b.obj_idx
                    || a.mat_idx != b.mat_idx
                    || (!replace_uv && (a.uv0 != b.uv0 || a.uv1 != b.uv1 || a.uv2 != b.uv2 || a.extra_uv != b.extra_uv))
                    || !finite(b)
                    || !is_zero(self.ctx.mats[a.mat_idx as usize].emission)
                    || self.buffers.voronoi.iter().any(|(i, _)| *i == a.mat_idx as usize)
            })
        {
            return Err("topology, UV, emission or local texture change requires recapture".into());
        }
        // The global light table depends on the scene radius. Rebuild its
        // probabilities only if the radius changes. Preserve edited poses.
        let radius = Bounds::scene(&self.leaves).radius();
        tris[start..end].copy_from_slice(updated);
        for i in start / LEAF..end.div_ceil(LEAF) {
            self.leaves[i] = Bounds::leaf(&tris[i * LEAF..((i + 1) * LEAF).min(tris.len())]);
        }
        let bounds = Bounds::scene(&self.leaves);
        let after = bounds.radius();
        if radius != after {
            let mut new = build_light_set(
                self.scene, tris, after, &self.ctx.mats, &self.ctx.env, sample_uv_emitters(self.scene),
            );
            new.analytic = std::mem::take(&mut self.ctx.lights.analytic);
            self.ctx.lights = new;
            if !self.buffers.portals.is_empty() {
                add_portal_entry(&mut self.ctx.lights, &self.ctx.env);
            }
        }
        if replace_uv {
            self.buffers.update_uv(start, updated);
        }
        self.buffers.dirty(start..end, bounds.scale());
        Ok(())
    }

    /// Leave room in the CPU and Metal buffers for small changes in vertex
    /// count. This is a capacity hint only, applied before the first frame.
    pub fn with_edit_capacity(mut self, triangles: usize) -> Self {
        let spare = triangles.min(65536);
        self.ctx.tris.reserve_exact(spare);
        self.ctx.lights.tri_to_mesh.reserve_exact(spare);
        self.buffers.spare = spare;
        self
    }

    /// Splice an independent non-emitting mesh without reevaluating the
    /// rest of the scene. Object and material identities stay stable, but
    /// following triangle IDs, UVs and mesh-light indices can move.
    pub fn replace_world_block(&mut self, slot: u32, updated: Vec<PackedTri>) -> Result<(), String> {
        let tris = &mut self.ctx.tris;
        let start = tris.partition_point(|t| t.obj_idx < slot);
        let end = tris.partition_point(|t| t.obj_idx <= slot);
        if self.leaves.is_empty()
            || start == end
            || updated.is_empty()
            || self.buffers.curves.is_some()
            || updated.len() > 6_000_000
            || tris.len() - (end - start) + updated.len() > 6_000_000
        {
            return Err("invalid topology patch".into());
        }
        let mat = tris[start].mat_idx;
        if !is_zero(self.ctx.mats[mat as usize].emission)
            || self.buffers.voronoi.iter().any(|(i, _)| *i == mat as usize)
            || tris[start..end].iter().any(|t| t.mat_idx != mat)
            || updated
                .iter()
                .any(|t| t.obj_idx != slot || t.mat_idx != mat || !finite(t))
        {
            return Err("requires a single stable non-emissive material".into());
        }
        // Never pad with degenerate faces. Changing the primitive stream
        // changes intersection tie breaking, even away from the edit.
        if updated.len() == end - start {
            return self.patch_slots(slot as usize..slot as usize + 1, &updated, true);
        }
        let old_radius = Bounds::scene(&self.leaves).radius();
        let inserted = updated.len();
        self.buffers.begin_resize(tris, start, end - start, &updated)?;
        tris.splice(start..end, updated);
        self.leaves.truncate(start / LEAF);
        let tail = &tris[self.leaves.len() * LEAF..];
        self.leaves.par_extend(tail.par_chunks(LEAF).map(Bounds::leaf));
        let bounds = Bounds::scene(&self.leaves);
        if bounds.radius() == old_radius {
            // This mesh is non-emissive. Only indices after its last
            // triangle move. Area, power, aliases and lamp poses are fixed.
            let lights = &mut self.ctx.lights;
            lights
                .tri_to_mesh
                .splice(start..end, std::iter::repeat_n(u32::MAX, inserted));
            for light in &mut lights.mesh {
                if light.tri as usize >= end {
                    light.tri = (light.tri as usize - (end - start) + inserted) as u32;
                }
            }
        } else {
            let mut lights = build_light_set(
                self.scene, tris, bounds.radius(), &self.ctx.mats, &self.ctx.env, sample_uv_emitters(self.scene),
            );
            lights.analytic = std::mem::take(&mut self.ctx.lights.analytic);
            if !self.buffers.portals.is_empty() {
                add_portal_entry(&mut lights, &self.ctx.env);
            }
            self.ctx.lights = lights;
        }
        self.buffers
            .topology_changed(tris, start, end - start, inserted, bounds.scale());
        Ok(())
    }

    pub fn render(&mut self, samples: u32, seed: u64, denoise: bool) -> Result<(ImageBuffer, PathTraceStats), String> {
        let start = Instant::now();
        let opts = PathTraceOptions {
            samples,
            seed,
            denoise,
            ..self.opts.clone()
        };
        let win = Window::full(opts.width.max(1), opts.height.max(1));
        let spp = samples.max(1);
        let denoise = denoise && win.w >= 4 && win.h >= 4 && !denoise_disabled_by_env();
        // The preview network tends to erase detail on paths that travel
        // through multiple fibers or scatter beneath the first surface.
        let transmissive = self.buffers.curves.is_some()
            || !self.buffers.scatter.is_empty()
            || self.ctx.mats.iter().any(|m| m.m.transmission > 1e-4);
        let nn = denoise && pick_denoiser(true, spp, win.film_npx(), transmissive) == Denoiser::MetalNn;
        let timed = std::env::var_os("NB_FIRST_FRAME_TIMING").is_some();
        let device_start = Instant::now();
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
        let finish_start = Instant::now();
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
            self.scene.environment.bloom.as_ref(),
            None,
        );
        let display_start = Instant::now();
        let image = apply_still_look(self.scene, &opts, result);
        if timed {
            eprintln!(
                "NB_STAGE device_wall {:.6}",
                (finish_start - device_start).as_secs_f64() * 1000.
            );
            eprintln!(
                "NB_STAGE film {:.6}",
                (display_start - finish_start).as_secs_f64() * 1000.
            );
            eprintln!("NB_STAGE look {:.6}", display_start.elapsed().as_secs_f64() * 1000.);
        }
        Ok(image)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neoblender_ir::{Camera, EnvPreset, ImageMap, MaterialMaps, SceneObject, TriMesh};

    #[test]
    fn world_edit_preparation_matches_rebuild_and_fails_before_commit() {
        let mut scene = Scene::default();
        scene.environment.preset = EnvPreset::Solid;
        scene.cameras = vec![Camera {
            position: [0., 0., 3.],
            target: [0.; 3],
            up: [0., 1., 0.],
            ..Default::default()
        }];
        scene.materials.clear();
        scene.materials.insert("paint".into(), Material::default());
        let lamp = |x: f64| neoblender_ir::Light {
            id: "window".into(),
            color: [1., 0.8, 0.4],
            energy: 12.,
            kind: LightKind::Area {
                position: [x, 0., 3.],
                target: [x, 0., 1.],
                size: [2., 1.],
            },
        };
        scene.lights = vec![lamp(0.)];
        let opts = PathTraceOptions {
            width: 640,
            height: 360,
            device: RenderDevice::Gpu,
            ..Default::default()
        };
        let t = PackedTri {
            v0: [0.; 3],
            e1: [1., 0., 0.],
            e2: [0., 1., 0.],
            geo_n: [0., 0., 1.],
            n0: [0., 0., 1.],
            n1: [0., 0., 1.],
            n2: [0., 0., 1.],
            uv0: [0.; 2],
            uv1: [0.; 2],
            uv2: [0.; 2],
            extra_uv: [[0.; 2]; 3],
            obj_idx: 0,
            mat_idx: 1,
        };
        let profiles = [AreaProfile {
            axis: Some([1., 0., 0.]),
            ..Default::default()
        }];
        let mut tris = vec![t; LEAF * 2 + 1];
        let last = tris.len() - 1;
        tris[last].obj_idx = 1;
        let mut still =
            PreparedMetalStill::from_world_triangles(&scene, &opts, [0.; 2], 0., &profiles, tris.clone(), 2).unwrap();
        assert!(still.edit_surface("paint", Some([0.; 3]), Some(f32::NAN)).is_err());
        assert_eq!(still.ctx.mats[1].m.base_color, scene.materials["paint"].base_color);
        let mut bad = tris[last];
        bad.uv1 = [1.; 2];
        assert!(still.edit_world_blocks(1..2, &[bad]).is_err());
        assert_eq!(still.ctx.tris[last], tris[last]);
        let mut wrong = lamp(1.);
        wrong.energy = 5.;
        assert!(still.move_lamp(0, wrong, profiles[0].axis).is_err());

        let mut fresh = scene.clone();
        fresh.materials.get_mut("paint").unwrap().roughness = 0.4;
        fresh.cameras[0].lens_mm = 67.;
        fresh.lights[0] = lamp(-1.);
        tris[last].v0[0] = 17.;
        still.edit_surface("paint", None, Some(0.4)).unwrap();
        still.edit_camera(fresh.cameras[0].clone(), [0.1, 0.2], 0.3).unwrap();
        still.move_lamp(0, lamp(-1.), profiles[0].axis).unwrap();
        still.edit_world_blocks(1..2, &tris[last..]).unwrap();
        let comparison =
            PreparedMetalStill::from_world_triangles(&fresh, &opts, [0.1, 0.2], 0.3, &profiles, tris, 2).unwrap();
        assert_eq!(still.ctx.tris, comparison.ctx.tris);
        assert_eq!(still.ctx.mats[1].m, comparison.ctx.mats[1].m);
        assert_eq!(still.camera.half_w, comparison.camera.half_w);
        assert_eq!(still.ctx.pixel_spread, comparison.ctx.pixel_spread);
        assert_eq!(still.buffers.film, comparison.buffers.film);
        assert_eq!(still.ctx.lights.sel_cdf, comparison.ctx.lights.sel_cdf);
        let unpack = |s: &PreparedMetalStill| match s.ctx.lights.analytic[0].shape {
            LightShape::Rect { c, u, v, n, .. } => [c, u, v, n],
            _ => panic!("not a rect"),
        };
        assert_eq!(unpack(&still), unpack(&comparison));
        assert_eq!(
            Bounds::scene(&still.leaves).radius(),
            scene_radius_from_tris(&comparison.ctx.tris)
        );
        assert!(still.replace_world_block(1, vec![]).is_err());
        let mut recut = t;
        recut.uv1 = [0.3, 0.8];
        still.replace_world_block(0, vec![recut; last]).unwrap();
        assert_eq!(still.ctx.tris[0], recut);
        assert_eq!(still.ctx.tris[1].uv1, [0.3, 0.8]);
        assert_eq!(still.ctx.tris[last], comparison.ctx.tris[last]);
        still.replace_world_block(0, vec![t; last]).unwrap();
        assert!(still.replace_world_block(0, vec![]).is_err());
        assert!(still.replace_world_block(0, vec![bad]).is_err());
        assert_eq!(still.ctx.tris, comparison.ctx.tris);
        let mut longer = vec![t; LEAF * 3 + 5];
        longer[0].v0[2] = -29.;
        longer[2].uv2 = [0.4, 0.8];
        still.replace_world_block(0, longer.clone()).unwrap();
        longer.push(comparison.ctx.tris[last]);
        assert_eq!(still.ctx.tris, longer);
        assert_eq!(Bounds::scene(&still.leaves).radius(), scene_radius_from_tris(&longer));
        assert_eq!(unpack(&still), unpack(&comparison));
        still.replace_world_block(0, vec![t]).unwrap();
        assert_eq!(still.ctx.tris, vec![t, comparison.ctx.tris[last]]);
        assert_eq!(still.leaves.len(), 1);

        // The following emitter's ID moves, but its area, selection
        // probability and power stay fixed. Compare against a clean build.
        let mut glow = Material::default();
        glow.emission = [1.; 3];
        glow.emission_strength = 4.;
        fresh.materials.insert("z light".into(), glow);
        let light = PackedTri {
            obj_idx: 1,
            mat_idx: 2,
            v0: [2., 0., 3.],
            ..t
        };
        let make = |ts| PreparedMetalStill::from_world_triangles(&fresh, &opts, [0.; 2], 0., &profiles, ts, 2).unwrap();
        let mut resized = make(vec![t, light]);
        assert!(resized.replace_world_block(1, vec![light, light]).is_err());
        resized.replace_world_block(0, vec![t, t, t]).unwrap();
        let clean = make(vec![t, t, t, light]);
        assert_eq!(resized.ctx.lights.tri_to_mesh, clean.ctx.lights.tri_to_mesh);
        assert_eq!(resized.ctx.lights.mesh[0].tri, 3);
        assert_eq!(resized.ctx.lights.sel_pdf, clean.ctx.lights.sel_pdf);
        resized.replace_world_block(0, vec![t]).unwrap();
        assert_eq!(resized.ctx.lights.mesh[0].tri, 1);
        assert_eq!(resized.ctx.lights.tri_to_mesh, vec![u32::MAX, 0]);
    }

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
        let mut other = scene.clone();
        other.objects.remove("red");
        let _ = crate::render_pathtrace_gpu_only(&other, &ev, &opts).unwrap();
        assert_eq!(red.rgba, front.render(2, opts.seed, false).unwrap().0.rgba);
    }
}
