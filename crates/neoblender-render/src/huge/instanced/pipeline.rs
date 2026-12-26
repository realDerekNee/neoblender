//! A hint may start compilation, but cannot provide geometry, node data or
//! any shader used without a byte-for-byte check against the final graph.
use super::*;

// The host and Metal must agree on the last queue. Scattering queues
// thin out quickly. Finish the tail in the current shader invocation,
// preserving the transport depth and all subsequent random draws.
pub(super) fn queued_depth(scattering: bool) -> usize {
    if scattering {
        2
    } else {
        12
    }
}

#[derive(Deserialize)]
pub(super) struct Inputs {
    pub w: u32,
    pub h: u32,
    pub depth: f32,
    pub radius: f32,
    pub round: bool,
    #[serde(default)]
    pub separate_channels: bool,
    #[serde(default)]
    pub pixel_filter: footprint::Filter,
}

impl Inputs {
    pub fn from_scene(spec: &Spec, w: u32, h: u32) -> Self {
        Self {
            w,
            h,
            depth: spec.camera[6][0],
            radius: spec.camera[7][3],
            pixel_filter: spec.pixel_filter,
            round: spec.stats.strands > 0,
            separate_channels: !spec.light_tree && spec.lamps.iter().any(|l| matches!(l[4][3] as u32 & 6, 2 | 4)),
        }
    }
}

#[derive(Deserialize)]
struct Hint {
    inputs: Inputs,
    programs: Vec<Value>,
}

pub(super) struct Plan {
    pub source: String,
    pub entries: Vec<&'static str>,
    pub group: u32,
    pub pending_size: usize,
    pub specialize: bool,
    pub reconstruct: bool,
    pub deferred: bool,
    pub wave: bool,
    pub query: bool,
}

impl Plan {
    pub fn same_code(&self, code: &(String, Vec<&str>)) -> bool {
        self.source == code.0 && self.entries == code.1
    }
}
pub(super) struct Generator<'a> {
    pub layer_offset: usize,
    pub spp: u32,
    pub profile: bool,
    pub adaptive: bool,
    pub debug: &'a str,
}
impl Generator<'_> {
    pub fn build(
        &self,
        inputs: Inputs,
        registers: usize,
        features: &features::Features,
        shadows: &Shadows,
        layouts: &Layouts,
    ) -> Plan {
        let Inputs {
            w,
            h,
            depth,
            radius,
            round,
            separate_channels,
            pixel_filter,
        } = inputs;
        let Generator {
            layer_offset,
            spp,
            profile,
            adaptive,
            debug,
        } = *self;

        let pending_size = (w * h) as usize * 64 * (depth.clamp(0., 8.) as usize + 1);
        // Scattering needs depth-ordered segments. Surface-only paths can move
        // direct visibility to a separate shader, including through null fog.
        let deferred = !profile
            && !shadows.scattering
            && (0.0..=8.).contains(&depth)
            && depth.fract() == 0.
            && pending_size <= 768 << 20;
        // Long surface paths diverge too. Regroup indirect hits within the same
        // bounded continuation budget. Keep short paths and the two-PDF
        // shadow estimator on the deferred pipeline. Use the scene's original
        // light proposal regardless of where visibility is evaluated.
        let within_budget = w * h <= 3_000_000;
        // Wave continuations reuse two buffers at every depth. A scene
        // that cannot afford a full shadow queue can still fit here.
        // The 4096-byte counter block allows 16 counters plus 13 x 64 bins.
        let surface_wave = !profile
            && !shadows.scattering
            && within_budget
            && depth >= 4.0
            && depth.fract() == 0.
            && (!layouts.fallback || !deferred)
            && !layouts.bodies.is_empty()
            && !shadows.fallback
            && !(separate_channels && shadows.ray_dependent != 0);
        let deferred = deferred && !surface_wave;
        let wave = surface_wave
            || (!profile && shadows.scattering && (1.0..=12.).contains(&depth) && depth.fract() == 0. && within_budget);

        // The gather is independent of the continuation and shadow queues.
        // Harris fits a 3x3 stencil. For a Gaussian the UI width is
        // four standard deviations and we retain the full six-sigma tail.
        let gaussian = pixel_filter == footprint::Filter::Gaussian;
        let reconstruct = !profile
            && (adaptive
                || ((0.5..=1.5).contains(&radius)
                    && ((gaussian && w >= 5 && h >= 5)
                        || (pixel_filter == footprint::Filter::BlackmanHarris && w >= 2 && h >= 2))));
        let adaptive = adaptive && reconstruct;
        let debug = if adaptive {
            format!("{debug}#define NB_ADAPTIVE 1\n")
        } else {
            debug.to_owned()
        };
        let debug = format!(
            "{debug}#define NB_FOOTPRINT {}\n#define NB_FILTER_GAUSS {}\n",
            u8::from(reconstruct),
            u8::from(gaussian)
        );

        let debug = format!(
            "{debug}#define NB_DEFER {}\n#define NB_ROUND {}\n",
            u8::from(deferred),
            u8::from(round)
        );
        let query = !profile && !shadows.scattering && !shadows.fallback;
        let debug = format!("{debug}#define NB_QUERY {}\n", u8::from(query));
        let group = sample_group(w * h, spp, deferred.then_some(pending_size), wave);
        // Convergence decisions cannot fall in the middle of a group.
        let group = if adaptive && crate::adaptive::STEP % group != 0 {
            1
        } else {
            group
        };
        let queue_depth = queued_depth(shadows.scattering);
        let debug = format!(
            "{debug}#define NB_GROUP {group}u\n#define NB_QUEUE_DEPTH {queue_depth}u\n#define NB_WAVE {}\n{}",
            u8::from(wave),
            features.defines()
        );
        let debug = format!(
            "{debug}#define NB_GENERATED_SHIFT {}\n",
            u8::from(features.generated_shift)
        );
        let debug = format!("{debug}#define NB_MIXED_BOUNDARY {}\n", u8::from(features.mixed));
        let debug = format!("{debug}#define NB_NODE_QUERIES {}\n", u8::from(features.queries));
        let reference = crate::pathtracer::physics_reference();
        let unclamped = crate::pathtracer::physics_unclamped();
        let debug = format!("{debug}#define NB_LAYER_BASE {layer_offset}u\n");
        // Only projects that classify diffuse and glossy rays separately
        // need a closure-specific proposal. For the non-tree distribution
        // Cycles splits the reference PDF between mesh and analytic lights.
        let debug = if separate_channels {
            let scale = if features.emitter { "0.5f" } else { "1.f" };
            format!("{debug}#define NB_MASKED_LIGHT_PDF {scale}\n")
        } else {
            debug
        };
        let source = format!(
        "{debug}#define NB_PROJECT_REGS {registers}\n#define NB_INSTANCED 1\n#define NB_NODES 1\n#define NB_REF {}\n#define NB_RECIPROCAL NB_REF\n#define NB_UNCLAMPED {}\n{}",
        u8::from(reference),
        u8::from(unclamped),
        include_str!("../base.metal")
            .replace("// NB_NODE_LIBRARY", include_str!("../../material_nodes.metal"))
            .replace(
                "// NB_INSTANCED_LIBRARY",
                &include_str!("../instanced.metal")
                    .replace("// NB_ADAPTIVE_LIBRARY", if adaptive { include_str!("adaptive.metal") } else { "" })
                    .replace("// SHADOW_GRAPH", &shadows.source())
            )
    );
        let specialize = !profile && !layouts.bodies.is_empty() && (!shadows.scattering || !layouts.fallback);
        let source = if specialize {
            source.replace("// NB_COMPILED_GRAPH", &layouts.source())
        } else {
            source
        };
        let source = if !profile && shadows.scattering && layouts.media != 0 {
            source.replace("// NB_MEDIUM_GRAPH", &layouts.medium_source())
        } else {
            source.replace("// NB_MEDIUM_GRAPH", "return node_eval(g,q,r);")
        };
        // Material layouts determine the shader. Neither mesh upload nor acceleration
        // structure construction needs it. Joining a scoped worker also fences error
        // paths so no compiler can outlive the frame's resource guard.
        let mut entries = vec!["trace_instanced"];
        if wave {
            entries.extend(["order_paths", "dispatch_paths"]);
            if !reconstruct && group > 1 {
                entries.push("fold_samples");
            }
        }
        if deferred {
            entries.push("resolve_instanced");
        }
        if reconstruct {
            if adaptive {
                entries.push("filter_camera");
            }
            entries.push("reconstruct_instanced");
        }
        if profile {
            entries.push("replay_instanced");
        }

        Plan {
            source,
            entries,
            group,
            pending_size,
            specialize,
            reconstruct,
            deferred,
            wave,
            query,
        }
    }
    pub fn predict(&self, dir: &Path) -> Result<Plan> {
        let file = File::open(dir.join("programs.json")).map_err(|e| e.to_string())?;
        let hint: Hint = serde_json::from_reader(BufReader::new(file)).map_err(|e| e.to_string())?;
        self.plan_programs(dir, hint)
    }

    /// Read only the program manifest of a completed full-frame export. No
    /// per-pixel data, geometry, BVH or texture slabs are loaded.
    pub fn plan_snapshot(&self, dir: &Path) -> Result<Plan> {
        if dir.join("delta.json").try_exists().map_err(|e| e.to_string())? {
            return Err("precompile a complete snapshot, not a delta".into());
        }
        let file = File::open(dir.join("native.json")).map_err(|e| e.to_string())?;
        let spec: Spec = serde_json::from_reader(BufReader::new(file)).map_err(|e| e.to_string())?;
        if spec.border.is_some() {
            return Err("precompile requires a full-frame snapshot".into());
        }
        let inputs = Inputs::from_scene(&spec, spec.width, spec.height);
        self.plan_programs(
            dir,
            Hint {
                inputs,
                programs: spec.materials,
            },
        )
    }

    fn plan_programs(&self, dir: &Path, hint: Hint) -> Result<Plan> {
        if !(1..=32768).contains(&hint.programs.len())
            || !(1..=10_000_000).contains(&(u64::from(hint.inputs.w) * u64::from(hint.inputs.h)))
        {
            return Err("invalid compilation hint".into());
        }
        let mut features = features::Features::default();
        let mut shadows = Shadows::default();
        let mut layouts = Layouts::default();
        let mut atlas = Atlas::streaming();
        let mut registers = 0;
        for mut m in hint.programs {
            // Compilation is independent of per-instance numbers, attribute
            // offsets and stream lengths. Plan one triangle and read no assets.
            m["node_instance"] = json!(vec![[0.; 4]; 11]);
            m["node_attr"] = json!(0);
            let mut p = Program::layout_instanced(dir, &m, &mut atlas, 3)?;
            features.observe(&m);
            shadows.add(&m, &mut p);
            registers = registers.max(registers::compact(&mut p));
            layouts.observe(&mut p);
        }
        Ok(self.build(hint.inputs, registers, &features, &shadows, &layouts))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regroup_surface_hits_without_enabling_media_or_losing_special_shadow_paths() {
        let plan = |depth, w, profile, split, ray_dependent, fallback, scattering| {
            Generator {
                layer_offset: 0,
                spp: 12,
                profile,
                adaptive: false,
                debug: "#define NB_BORDER 0\n",
            }
            .build(
                Inputs {
                    w,
                    h: 1080,
                    depth,
                    radius: 1.5,
                    round: false,
                    separate_channels: split,
                    pixel_filter: Default::default(),
                },
                8,
                &features::Features::default(),
                &Shadows {
                    scattering,
                    ray_dependent,
                    ..Default::default()
                },
                &Layouts {
                    bodies: vec![String::new()],
                    fallback,
                    ..Default::default()
                },
            )
        };
        let surface = plan(4., 1920, false, false, 0, false, false);
        assert!(surface.wave && surface.query && surface.reconstruct && !surface.deferred);
        assert!(surface.entries.contains(&"order_paths"));
        assert!(!surface.entries.contains(&"resolve_instanced"));
        assert!(surface.source.contains("#define NB_SCATTERING 0"));
        assert_eq!(surface.group, 4);
        for depth in [8., 12., 13., 18., 32.] {
            let long = plan(depth, 1440, false, false, 0, true, false);
            assert!(long.wave && long.specialize && !long.deferred);
            assert!(long.pending_size > 768 << 20);
        }
        let deep = plan(18., 1440, false, false, 0, false, false);
        assert!(deep.wave && deep.source.contains("#define NB_QUEUE_DEPTH 12u"));
        assert!(!plan(18.5, 1440, false, false, 0, false, false).wave);
        for p in [
            plan(3., 1920, false, false, 0, false, false),
            plan(4., 1920, false, true, 2, false, false),
            plan(4., 1920, false, false, 0, true, false),
        ] {
            assert!(p.deferred && !p.wave);
        }
        assert!(!plan(4., 1920, true, false, 0, false, false).wave);
        assert!(!plan(4., 3072, false, false, 0, false, false).wave);
        let medium = plan(4., 1920, false, false, 0, false, true);
        assert!(medium.wave && !medium.query && !medium.deferred);
        assert!(medium.source.contains("#define NB_SCATTERING 1"));
        assert!(medium.source.contains("#define NB_QUEUE_DEPTH 2u"));
    }

    #[test]
    fn invalid_plans_never_reach_the_compiler() {
        let generator = Generator {
            layer_offset: 0,
            spp: 16,
            profile: false,
            adaptive: false,
            debug: "",
        };
        let inputs = |w| Inputs {
            w,
            h: 1080,
            depth: 4.,
            radius: 1.5,
            round: false,
            separate_channels: false,
            pixel_filter: Default::default(),
        };
        for (width, materials) in [(0, 1), (2160, 0), (u32::MAX, 1)] {
            let hint = Hint {
                inputs: inputs(width),
                programs: vec![json!({}); materials],
            };
            assert!(matches!(generator.plan_programs(Path::new("."),hint),
                             Err(ref msg) if msg == "invalid compilation hint"));
        }
    }

    #[test]
    fn precompile_rejects_the_first_sample_count_above_the_camera_limit() {
        // A precompile request must not use diagnostic state or launch Metal
        // unless its arguments are valid.
        for spp in [1, 4097, 8192] {
            assert!(crate::huge::instanced::CAMERA_SPP.contains(&spp));
        }
        let first_unsupported = *crate::huge::instanced::CAMERA_SPP.end() + 1;
        assert_eq!(first_unsupported, 8193);
        for spp in [0, first_unsupported, u32::MAX] {
            assert_eq!(
                precompile(Path::new("."), spp).unwrap_err(),
                "invalid precompile request"
            );
        }
    }

    #[test]
    fn preview_requires_both_source_and_pipeline_family() {
        let build = |strands, registers, separate_channels, emitter| {
            let generator = Generator {
                layer_offset: 0,
                spp: 9,
                profile: false,
                adaptive: false,
                debug: "#define NB_BORDER 0\n",
            };
            generator.build(
                Inputs {
                    w: 2160,
                    h: 1080,
                    depth: 4.,
                    radius: 1.5,
                    round: strands,
                    separate_channels,
                    pixel_filter: Default::default(),
                },
                registers,
                &features::Features {
                    emitter,
                    ..Default::default()
                },
                &Shadows {
                    scattering: true,
                    ..Default::default()
                },
                &Layouts::default(),
            )
        };
        let hint = build(true, 30, false, false);
        let mut signature = (hint.source, hint.entries);
        assert!(build(true, 30, false, false).same_code(&signature));
        assert!(!build(true, 31, false, false).same_code(&signature));
        assert!(!build(false, 30, false, false).same_code(&signature));
        // A change in emitter class matters for a split-visibility project only.
        assert!(build(true, 30, false, true).same_code(&signature));
        assert!(!build(true, 30, true, false).same_code(&signature));
        let split = build(true, 30, true, false);
        assert!(!build(true, 30, true, true).same_code(&(split.source, split.entries)));
        signature.1.pop();
        assert!(!build(true, 30, false, false).same_code(&signature));
    }
}
