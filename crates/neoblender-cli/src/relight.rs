//! Capture and reuse a full frame without keeping a scene process running.
use crate::{artifact, json_mode, report_field};
use neoblender_kernel::evaluate_frame;
use neoblender_render::{parse_light_gains, render_hdr_grouped, HdrFrame, LightMixer, PathTraceOptions, ViewTransform};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufReader, BufWriter},
    path::Path,
    time::Instant,
};

fn elapsed(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.
}

#[derive(Default, Clone, Copy)]
pub(crate) enum Compression {
    #[default]
    None,
    Zip,
}

impl Compression {
    pub(crate) fn parse(value: &str) -> Result<Self, String> {
        match value {
            "none" => Ok(Self::None),
            "zip" => Ok(Self::Zip),
            _ => Err("--exr-compression expects zip or none".to_string()),
        }
    }

    fn write(self, hdr: &HdrFrame, path: &Path, file: File, details: &mut Value) -> Result<(), String> {
        let start = Instant::now();
        let output = BufWriter::new(&file);
        match self {
            Self::None => hdr.write_exr(output),
            Self::Zip => hdr.write_exr_zip(output),
        }
        .map_err(|e| format!("{}: {e}", path.display()))?;
        details["compression"] = json!(match self {
            Self::Zip => "zip",
            Self::None => "none",
        });
        details["bytes"] = json!(file.metadata().map_err(|e| format!("{}: {e}", path.display()))?.len());
        details["write_ms"] = json!(elapsed(start));
        Ok(())
    }
}

pub(crate) fn capture(
    scene: &neoblender_ir::Scene,
    frame: f64,
    opts: &PathTraceOptions,
    aliases: &BTreeMap<String, String>,
    compression: Compression,
    file: &Path,
    png: Option<&Path>,
) -> Result<(), String> {
    let start = Instant::now();
    let ev = evaluate_frame(scene, frame);
    let hdr = render_hdr_grouped(scene, &ev, opts, aliases)?;
    let st = &hdr.stats;
    let mut details = json!({"width":hdr.width,"height":hdr.height,"requested_spp":opts.samples,
        "device":st.device,"trace_ms":st.trace_ms,"denoise_ms":st.denoise_ms,"denoiser":st.denoiser,
        "groups":hdr.groups.keys().collect::<Vec<_>>(),"look":opts.view.name(),"exposure":opts.exposure,"seed":opts.seed});
    if opts.glass_samples > opts.samples {
        details["requested_glass_spp"] = json!(opts.glass_samples);
    }
    let f = File::create(file).map_err(|e| format!("{}: {e}", file.display()))?;
    compression.write(&hdr, file, f, &mut details)?;
    details["ms"] = json!(elapsed(start));
    artifact(file, "lightmix", details.clone());
    if !json_mode() {
        println!(
            "LIGHTMIX {}: {} groups at {}x{} in {:.1}ms",
            file.display(),
            hdr.groups.len(),
            hdr.width,
            hdr.height,
            elapsed(start)
        );
    }
    if let Some(path) = png {
        let img = hdr.display(&hdr.beauty, scene, opts.view, opts.exposure)?;
        img.save_png(path)?;
        details["capture"] = json!(file);
        details["ms"] = json!(elapsed(start));
        if let Some(profile) = neoblender_render::tonemap::agx_profile(opts.view) {
            details["agx_profile"] = json!(profile);
        }
        artifact(path, "pathtrace", details);
        if !json_mode() {
            println!("PATHTRACE {} from {}", path.display(), file.display());
        }
    }
    Ok(())
}

struct Edit {
    gains: BTreeMap<String, [f32; 3]>,
    view: ViewTransform,
    exposure: f32,
}

fn edit(frame: &HdrFrame, spec: &Value) -> Result<Edit, String> {
    let data = spec.as_object().ok_or("expected a JSON object")?;
    for k in data.keys() {
        if !matches!(k.as_str(), "gains" | "look" | "view" | "exposure") {
            return Err(format!("unknown edit field {k:?}"));
        }
    }
    if data.contains_key("look") && data.contains_key("view") {
        return Err("specify one of look or view".into());
    }
    let gains = data
        .get("gains")
        .map(parse_light_gains)
        .transpose()?
        .unwrap_or_default();
    if let Some(key) = gains.keys().find(|k| !frame.groups.contains_key(k.as_str())) {
        return Err(format!(
            "unknown light group {key:?}, expected one of {:?}",
            frame.groups.keys()
        ));
    }
    let view = data
        .get("look")
        .or_else(|| data.get("view"))
        .map(|v| {
            v.as_str()
                .and_then(ViewTransform::from_str_loose)
                .ok_or("unknown view transform")
        })
        .transpose()?
        .unwrap_or(frame.options().view);
    let exposure = data
        .get("exposure")
        .map(|v| {
            v.as_f64()
                .map(|n| n as f32)
                .filter(|v| v.is_finite())
                .ok_or("exposure must be finite")
        })
        .transpose()?
        .unwrap_or(frame.options().exposure);
    Ok(Edit { gains, view, exposure })
}

pub(crate) fn run(args: &[String]) -> Result<(), String> {
    let input = args.first().ok_or("relight needs a NeoBlender LightMix .exr file")?;
    let (mut out, mut batch) = (None, None);
    let mut single = json!({});
    let mut repack = None;
    let mut i = 1;
    while i < args.len() {
        let flag = &args[i];
        let value = args
            .get(i + 1)
            .filter(|s| !s.starts_with("--"))
            .ok_or_else(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--out" | "-o" => out = Some(Path::new(value)),
            "--batch" => batch = Some(value),
            "--agx-lut" => {}
            "--exr-compression" => repack = Some(Compression::parse(value)?),
            "--gains" => single["gains"] = serde_json::from_str(value).map_err(|_| "--gains expects a JSON object")?,
            "--look" | "--view-transform" => single["look"] = json!(value),
            "--exposure" => single["exposure"] = json!(crate::parse_value::<f32>(flag, value)?),
            other => return Err(format!("unknown relight argument {other:?}")),
        }
        i += 2;
    }
    let out = out.ok_or("relight requires --out")?;
    let table = crate::agx::source(&args[1..])?;
    if table.is_some() && repack.is_some() {
        return Err("--agx-lut requires a PNG edit, incompatible with --exr-compression".into());
    }
    if batch.is_some() && single != json!({}) {
        return Err("put all gains, look and exposure values in the --batch file".into());
    }
    if repack.is_some() {
        if batch.is_some() || single != json!({}) || !out.extension().is_some_and(|e| e.eq_ignore_ascii_case("exr")) {
            return Err("relight --exr-compression needs a new .exr file without edits or --batch".into());
        }
    } else if batch.is_none() && !out.extension().is_some_and(|e| e.eq_ignore_ascii_case("png")) {
        return Err("relight --out expects a .png file or, with --batch, a directory".into());
    }
    let t = Instant::now();
    let hdr = HdrFrame::read_exr(BufReader::new(File::open(input).map_err(|e| format!("{input}: {e}"))?))
        .map_err(|e| format!("{input}: {e}"))?;
    let load_ms = elapsed(t);
    let opts = hdr.options();
    let mut capture = json!({"path":input,"load_ms":load_ms,"width":hdr.width,"height":hdr.height,
        "samples":opts.samples,"seed":opts.seed,"groups":hdr.groups.keys().collect::<Vec<_>>() });
    if opts.glass_samples > opts.samples {
        capture["glass_samples"] = json!(opts.glass_samples);
    }
    report_field("capture", capture);
    if let Some(compression) = repack {
        // A repack never overwrites its source, even through a link or alias.
        let file = File::create_new(out).map_err(|e| format!("{}: {e}", out.display()))?;
        let mut details = json!({"width":hdr.width,"height":hdr.height,"trace_ms":0,"repacked":true});
        compression.write(&hdr, out, file, &mut details)?;
        details["ms"] = json!(elapsed(t));
        artifact(out, "lightmix", details);
        if !json_mode() {
            println!("LIGHTMIX {}: repacked {} groups", out.display(), hdr.groups.len());
        }
        return Ok(());
    }
    // Resolve all field names and gain triples before creating any output.
    let jobs = if let Some(path) = batch {
        let mut jobs = Vec::new();
        for (line, text) in fs::read_to_string(path)
            .map_err(|e| format!("{path}: {e}"))?
            .lines()
            .enumerate()
        {
            if text.trim().is_empty() {
                continue;
            }
            let spec = serde_json::from_str(text).map_err(|e| format!("{path}:{}: {e}", line + 1))?;
            let e = edit(&hdr, &spec).map_err(|e| format!("{path}:{}: {e}", line + 1))?;
            jobs.push((out.join(format!("edit_{}.png", jobs.len())), e));
        }
        if jobs.is_empty() {
            return Err("no edits in batch".into());
        }
        jobs
    } else {
        vec![(out.to_path_buf(), edit(&hdr, &single)?)]
    };
    // Even a later batch destination may link to the EXR, the list of
    // edits or an earlier PNG. Verify all names before editing any files.
    let mut files = crate::destinations::Files::default();
    crate::agx::protect(&mut files, table)?;
    files.add("capture", Path::new(input))?;
    if let Some(path) = batch {
        files.add("--batch", Path::new(path))?;
    }
    for (path, _) in &jobs {
        files.add("relight output", path)?;
    }
    if let Some(path) = table {
        if !jobs.iter().any(|(_, edit)| crate::agx::applies(edit.view)) {
            return Err("--agx-lut requires at least one agx or agx-punchy view".into());
        }
        crate::agx::load(path)?;
    }
    if batch.is_some() {
        fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    }
    let mut mixer = LightMixer::new(hdr);
    for (target, e) in jobs {
        let t = Instant::now();
        let image = mixer.image(&e.gains, e.view, e.exposure)?;
        let edit_ms = elapsed(t);
        image.save_png(&target)?;
        artifact(
            &target,
            "relight",
            json!({"gains":e.gains,"look":e.view.name(),"exposure":e.exposure,
            "agx_profile":neoblender_render::tonemap::agx_profile(e.view),
            "width":image.width,"height":image.height,"trace_ms":0,"edit_ms":edit_ms,"ms":elapsed(t)}),
        );
        if !json_mode() {
            println!("RELIGHT {} in {edit_ms:.2}ms", target.display());
        }
    }
    Ok(())
}
