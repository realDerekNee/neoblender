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

fn sheet_size(cols: u32, rows: u32, w: u32, h: u32, label: u32) -> Result<(u32, u32), String> {
    let width = cols.checked_mul(w).ok_or("invalid value for sheet width")?;
    let height = h
        .checked_add(label)
        .and_then(|v| rows.checked_mul(v))
        .ok_or("invalid value for sheet height")?;
    crate::requests::check_image(width, height)?;
    Ok((width, height))
}

#[test]
fn sheet_dimensions_include_labels_before_allocation() {
    assert_eq!(sheet_size(3, 2, 100, 40, 22).unwrap(), (300, 124));
    assert!(sheet_size(2, 1, u32::MAX, 1, 22).is_err());
    assert!(sheet_size(1, 2, 1, u32::MAX, 22).is_err());
    assert!(sheet_size(3, 3, 16384, 16384, 22).is_err());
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
    let (width, height) = sheet_size(cols, rows, cell_w, cell_h, LABEL)?;
    let mut sheet = ImageBuffer::new(width, height, [18, 18, 20, 255]);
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

/// The classic path is the default. Only studio shots at large coordinates (millimetre or centimetre units, or
/// anything more than 20 units from the origin) render on the speed kernel (`NB_RENDER_CORE`), which alone fixes their
/// Metal streaks. Metre-scale shots stay classic: at equal quality the kernel was no faster there (eq6) and it hung on
/// two 8192-spp references. A value the caller set wins either way (`NB_RENDER_CORE=1` opts in to the kernel).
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

/// One trace, every light balance (`neoblender_kernel::shot::balances`): the scene captured once by light group,
/// then relit per balance and laid out in a grid with the labels under each picture. `capture` is the script
/// evaluated with [`SceneSession::set_shot_capture`] (every light of each shot on at its preset power, dormant ones
/// included) and `specs` its shots; without shots, a balance's roles match lights whose id ends with `_<role>`.
/// Returns the sheet and, per cell, its label, balance name and the gains used.
pub fn light_sheet(
    capture: &neoblender_ir::Scene,
    specs: &[neoblender_kernel::shot::ShotSpec],
    frame: f64,
    opts: &PathTraceOptions,
    cols: u32,
) -> Result<(ImageBuffer, Vec<SheetCell>, f64), String> {
    use neoblender_kernel::shot;
    let (cw, ch) = (opts.width, opts.height);
    let all = shot::balances();
    let cols = cols.clamp(1, all.len() as u32);
    let rows = (all.len() as u32).div_ceil(cols);
    const LABEL: u32 = 22;
    let (width, height) = sheet_size(cols, rows, cw, ch, LABEL)?;
    let t = std::time::Instant::now();
    let ev = evaluate_frame(capture, frame);
    // The capture holds at most eight light groups: the shots' lights each get their own (the balances act on
    // them), the script's other lights share one. A line-up's eight lights fill the budget on their own; with more,
    // two traces (the shots' lights; the rest with world and emissive off) are added per cell.
    let shot_ids: std::collections::BTreeSet<String> = specs.iter().flat_map(|s| s.light_ids()).collect();
    let aliases: std::collections::BTreeMap<String, String> = if specs.is_empty() {
        Default::default()
    } else {
        capture
            .lights
            .iter()
            .filter(|l| !shot_ids.contains(&l.id))
            .map(|l| (l.id.clone(), "scene_lights".to_string()))
            .collect()
    };
    let (f, rest) = match neoblender_render::render_hdr_grouped(capture, &ev, opts, &aliases) {
        Ok(f) => (f, None),
        Err(e) if e.contains("8 analytic groups") && !aliases.is_empty() => {
            let mut shots = capture.clone();
            shots.lights.retain(|l| shot_ids.contains(&l.id));
            let mut others = capture.clone();
            others.lights.retain(|l| !shot_ids.contains(&l.id));
            let f = neoblender_render::render_hdr(&shots, &evaluate_frame(&shots, frame), opts)?;
            let o = neoblender_render::render_hdr_grouped(&others, &evaluate_frame(&others, frame), opts, &aliases)?;
            let off = [("world", [0.0f32; 3]), ("emissive", [0.0; 3])].map(|(k, v)| (k.to_string(), v));
            let (rest, _) = o.relight(&off.into_iter().collect())?;
            (f, Some(rest))
        }
        Err(e) => return Err(e),
    };
    let capture_ms = t.elapsed().as_secs_f64() * 1000.0;
    let mut sheet = ImageBuffer::new(width, height, [18, 18, 20, 255]);
    let mut cells = Vec::new();
    for (i, b) in all.iter().enumerate() {
        let mut gains = std::collections::BTreeMap::new();
        if specs.is_empty() {
            for (role, g) in b.gains {
                let suffix = format!("_{role}");
                for name in f.groups.keys().filter(|n| n.ends_with(&suffix)) {
                    gains.insert(name.clone(), *g);
                }
            }
        } else {
            for spec in specs {
                gains.extend(shot::balance_gains(spec, b));
            }
        }
        gains.retain(|k, _| f.groups.contains_key(k));
        let (mut hdr, _) = f.relight(&gains)?;
        if let Some(rest) = &rest {
            for (h, r) in hdr.iter_mut().zip(rest) {
                for c in 0..3 {
                    h[c] += r[c];
                }
            }
        }
        let img = f.display(&hdr, capture, opts.view, opts.exposure)?;
        let (cx, cy) = ((i as u32 % cols) * cw, (i as u32 / cols) * (ch + LABEL));
        sheet.blit(&img, cx, cy);
        sheet.draw_text_5x7(cx as i32 + 8, (cy + ch + 6) as i32, b.label, [230, 230, 235, 255], 2);
        cells.push(SheetCell {
            label: b.label,
            balance: b.name,
            gains,
        });
    }
    Ok((sheet, cells, capture_ms))
}

/// One cell of a light sheet: `balance` is what `shot(..., balance=)` takes for the same light.
pub struct SheetCell {
    pub label: &'static str,
    pub balance: &'static str,
    pub gains: std::collections::BTreeMap<String, [f32; 3]>,
}
