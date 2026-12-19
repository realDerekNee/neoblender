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
