//! Studio helpers shared by the CLI and MCP: the display settings a render uses (call arguments, else the scene's
//! own grade from `shot(...)`, else AgX at exposure 0) and the preset contact sheet (`--shots`, MCP mode `shots`):
//! the same subject under several `shot(...)` presets, one draft render each, in one picture.
use neoblender_dsl::SceneSession;
use neoblender_kernel::evaluate_frame;
use neoblender_render::{render_pathtrace_with_stats, ImageBuffer, PathTraceOptions, ViewTransform};

/// View transform and exposure for a render: explicit values win, then the scene's grade, then AgX / 0.
pub fn display_settings(
    scene: &neoblender_ir::Scene,
    look: Option<&str>,
    exposure: Option<f32>,
) -> Result<(ViewTransform, f32), String> {
    let grade = scene.environment.grade.as_ref();
    let view = match look.or_else(|| grade.and_then(|g| g.view.as_deref())) {
        Some(name) => ViewTransform::from_str_loose(name)
            .ok_or_else(|| format!("unknown view transform '{name}' (agx|agx-punchy|neutral|standard|aces-three)"))?,
        None => ViewTransform::AgX,
    };
    let exposure = exposure.or_else(|| grade.and_then(|g| g.exposure)).unwrap_or(0.0);
    Ok((view, exposure))
}

/// One cell of a contact sheet.
pub struct ShotCell {
    pub preset: String,
    pub ms: f64,
}

/// Renders the session's subject under each preset (the current shot's subject, else everything) at `cell_w` x
/// `cell_h` and `samples` spp, in a grid of `cols` columns with the preset names written under each picture.
pub fn contact_sheet(
    session: &SceneSession,
    presets: &[String],
    cell_w: u32,
    cell_h: u32,
    samples: u32,
    cols: u32,
) -> Result<(ImageBuffer, Vec<ShotCell>), String> {
    if presets.is_empty() {
        return Err("no presets to render".into());
    }
    let subject = session.current_shot().map(|(_, s)| s).unwrap_or_default();
    let subject_arg = if subject.is_empty() {
        "\"all\"".to_string()
    } else {
        format!(
            "[{}]",
            subject.iter().map(|s| format!("\"{s}\"")).collect::<Vec<_>>().join(",")
        )
    };
    let cols = cols.clamp(1, presets.len() as u32);
    let rows = (presets.len() as u32).div_ceil(cols);
    const LABEL: u32 = 22;
    let mut sheet = ImageBuffer::new(cols * cell_w, rows * (cell_h + LABEL), [18, 18, 20, 255]);
    let mut cells = Vec::new();
    for (i, p) in presets.iter().enumerate() {
        let t = std::time::Instant::now();
        let mut s = session.clone();
        s.eval_script(&format!("shot(\"{p}\", subject={subject_arg})"), false)
            .map_err(|e| format!("shot \"{p}\": {e}"))?;
        let (view, exposure) = display_settings(&s.scene, None, None)?;
        let ev = evaluate_frame(&s.scene, s.scene.timeline.start_frame as f64);
        let opts = PathTraceOptions {
            width: cell_w,
            height: cell_h,
            samples,
            view,
            exposure,
            ..PathTraceOptions::default()
        };
        let (img, _) = render_pathtrace_with_stats(&s.scene, &ev, &opts);
        let (cx, cy) = ((i as u32 % cols) * cell_w, (i as u32 / cols) * (cell_h + LABEL));
        sheet.blit(&img, cx, cy);
        sheet.draw_text_5x7(cx as i32 + 8, (cy + cell_h + 6) as i32, p, [230, 230, 235, 255], 2);
        cells.push(ShotCell {
            preset: p.clone(),
            ms: t.elapsed().as_secs_f64() * 1000.0,
        });
    }
    Ok((sheet, cells))
}

/// `"all"` or a comma list of presets, validated.
pub fn parse_presets(list: &str) -> Result<Vec<String>, String> {
    let names = neoblender_kernel::shot::preset_names();
    if list.trim().is_empty() || list.trim().eq_ignore_ascii_case("all") {
        return Ok(names.iter().map(|s| s.to_string()).collect());
    }
    list.split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| {
            neoblender_kernel::shot::preset(s)
                .map(|p| p.name.to_string())
                .ok_or_else(|| format!("unknown shot preset '{s}' (presets: {})", names.join(", ")))
        })
        .collect()
}

/// The last light-grouped capture of an MCP session (`nb_render` `mode: "relight"`): kept while the scene is the same
/// except for the display grade, so light gains, exposure and view changes only recombine and denoise.
pub struct LightMixCache {
    key: u64,
    frame: neoblender_render::HdrFrame,
}

static LIGHTMIX: std::sync::Mutex<Option<LightMixCache>> = std::sync::Mutex::new(None);

/// Everything that changes the traced picture (not the display grade), hashed: lights, materials, cameras, world,
/// objects and their meshes' sizes, the frame and the render size.
fn lightmix_key(scene: &neoblender_ir::Scene, frame: f64, w: u32, h: u32, samples: u32) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hs = std::collections::hash_map::DefaultHasher::new();
    let mut env = scene.environment.clone();
    env.grade = None;
    let parts = [
        serde_json::to_string(&scene.lights).unwrap_or_default(),
        serde_json::to_string(&scene.materials).unwrap_or_default(),
        serde_json::to_string(&scene.cameras).unwrap_or_default(),
        serde_json::to_string(&env).unwrap_or_default(),
        serde_json::to_string(&scene.objects).unwrap_or_default(),
        serde_json::to_string(&scene.animations).unwrap_or_default(),
    ];
    for p in &parts {
        p.hash(&mut hs);
    }
    for (id, m) in &scene.meshes {
        id.hash(&mut hs);
        m.positions.len().hash(&mut hs);
        m.indices.len().hash(&mut hs);
        if let Some(p) = m.positions.first() {
            p.map(f64::to_bits).hash(&mut hs);
        }
    }
    (frame.to_bits(), w, h, samples).hash(&mut hs);
    hs.finish()
}

/// Relit picture of the session's scene: captures light groups once (a full trace), then applies `gains` (group name
/// -> RGB multiplier) by recombining and denoising. Returns the picture, the group names, whether a trace ran, and
/// the milliseconds of the relight itself.
pub fn relight(
    scene: &neoblender_ir::Scene,
    frame: f64,
    opts: &PathTraceOptions,
    gains: &std::collections::BTreeMap<String, [f32; 3]>,
) -> Result<(ImageBuffer, Vec<String>, bool, f64), String> {
    let key = lightmix_key(scene, frame, opts.width, opts.height, opts.samples);
    let mut cache = LIGHTMIX.lock().map_err(|_| "light mix cache poisoned".to_string())?;
    let mut traced = false;
    if cache.as_ref().is_none_or(|c| c.key != key) {
        let ev = evaluate_frame(scene, frame);
        let f = neoblender_render::render_hdr(scene, &ev, opts)?;
        *cache = Some(LightMixCache { key, frame: f });
        traced = true;
    }
    let c = cache.as_ref().expect("filled above");
    let t = std::time::Instant::now();
    let (hdr, _) = c.frame.relight(gains)?;
    let img = c.frame.display(&hdr, scene, opts.view, opts.exposure)?;
    let names = c.frame.groups.keys().cloned().collect();
    Ok((img, names, traced, t.elapsed().as_secs_f64() * 1000.0))
}

/// Studio shots at large coordinates (millimetre or centimetre units, or anything more than 20 units from the
/// origin) render on the speed kernel (`NB_RENDER_CORE`), which fixes their Metal streaks; metre-scale shots keep the
/// classic path, which is faster on them. A value the caller set wins either way.
pub fn prefer_core_for(scene: &neoblender_ir::Scene) {
    if scene.environment.grade.is_none() || neoblender_ir::envvar::var_os("RENDER_CORE").is_some() {
        return;
    }
    let far = scene.meshes.iter().any(|(id, m)| {
        let used = scene.objects.values().any(|o| o.visible && &o.mesh_id == id);
        used && m.aabb().is_valid() && {
            let b = m.aabb();
            [b.min.x, b.min.y, b.min.z, b.max.x, b.max.y, b.max.z]
                .iter()
                .any(|v| v.abs() > 20.0)
        }
    });
    if scene.units != neoblender_ir::Units::Meters || far {
        std::env::set_var("NB_RENDER_CORE", "1");
    }
}

/// Light balances shown by `--lights`: (label, group-name prefix -> RGB gain). A prefix matches every group whose
/// name ends with it (`key` matches `shot_key`), so the same table works for any shot id; groups a scene lacks are
/// skipped.
const BALANCES: &[(&str, &[(&str, [f32; 3])])] = &[
    ("as lit", &[]),
    (
        "low key",
        &[
            ("key", [0.45, 0.45, 0.45]),
            ("top", [0.5, 0.5, 0.5]),
            ("kicker", [0.3, 0.3, 0.3]),
        ],
    ),
    (
        "edges",
        // Edge light carries the picture: the face lights almost off so the faces fall dark, the strips up, so only
        // the outline and the frame stay bright (a rim-lit silhouette).
        &[
            ("strip_l", [3.0, 3.0, 3.0]),
            ("strip_r", [3.0, 3.0, 3.0]),
            ("edge_l", [3.0, 3.0, 3.0]),
            ("edge_r", [3.0, 3.0, 3.0]),
            ("rim", [2.5, 2.5, 2.5]),
            ("key", [0.12, 0.12, 0.12]),
            ("top", [0.2, 0.2, 0.2]),
            ("kicker", [0.0, 0.0, 0.0]),
            ("fill", [0.2, 0.2, 0.2]),
        ],
    ),
    ("top lit", &[("top", [2.2, 2.2, 2.2]), ("key", [0.55, 0.55, 0.55])]),
    (
        "warm",
        &[
            ("key", [1.15, 0.92, 0.7]),
            ("top", [1.1, 0.9, 0.72]),
            ("fill", [1.1, 0.92, 0.75]),
        ],
    ),
    (
        "cool",
        &[
            ("key", [0.8, 0.92, 1.15]),
            ("top", [0.82, 0.93, 1.12]),
            ("strip_l", [0.8, 0.95, 1.2]),
            ("strip_r", [0.8, 0.95, 1.2]),
        ],
    ),
];

/// One trace, several light balances: the scene captured once by light group, then relit per balance and laid out
/// in a grid with the labels under each picture. Returns the sheet and, per cell, its label and the gains used.
pub fn light_sheet(
    scene: &neoblender_ir::Scene,
    frame: f64,
    opts: &PathTraceOptions,
    cols: u32,
) -> Result<
    (
        ImageBuffer,
        Vec<(String, std::collections::BTreeMap<String, [f32; 3]>)>,
        f64,
    ),
    String,
> {
    let t = std::time::Instant::now();
    let ev = evaluate_frame(scene, frame);
    let f = neoblender_render::render_hdr(scene, &ev, opts)?;
    let capture_ms = t.elapsed().as_secs_f64() * 1000.0;
    let groups: Vec<String> = f.groups.keys().cloned().collect();
    let (cw, ch) = (opts.width, opts.height);
    let cols = cols.clamp(1, BALANCES.len() as u32);
    let rows = (BALANCES.len() as u32).div_ceil(cols);
    const LABEL: u32 = 22;
    let mut sheet = ImageBuffer::new(cols * cw, rows * (ch + LABEL), [18, 18, 20, 255]);
    let mut cells = Vec::new();
    for (i, (label, table)) in BALANCES.iter().enumerate() {
        let mut gains = std::collections::BTreeMap::new();
        for (suffix, g) in table.iter() {
            for name in groups.iter().filter(|n| n.ends_with(suffix)) {
                gains.insert(name.clone(), *g);
            }
        }
        let (hdr, _) = f.relight(&gains)?;
        let img = f.display(&hdr, scene, opts.view, opts.exposure)?;
        let (cx, cy) = ((i as u32 % cols) * cw, (i as u32 / cols) * (ch + LABEL));
        sheet.blit(&img, cx, cy);
        sheet.draw_text_5x7(cx as i32 + 8, (cy + ch + 6) as i32, label, [230, 230, 235, 255], 2);
        cells.push((label.to_string(), gains));
    }
    Ok((sheet, cells, capture_ms))
}
