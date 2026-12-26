//! State local to one stdio session. Drop the capture at every committed
//! edit, reset and rollback. No mesh hashing on slider moves, and a vertex,
//! normal or visibility edit can never collide with an old fingerprint.
use neoblender_ir::Scene;
use neoblender_kernel::evaluate_frame;
use neoblender_render::{
    light_group_names, parse_light_gains, render_hdr_grouped, ImageBuffer, LightMixer, PathTraceOptions,
};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    time::Instant,
};

pub(super) struct Capture {
    frame: f64,
    opts: PathTraceOptions,
    aliases: BTreeMap<String, String>,
    sources: Vec<(String, Vec<u8>)>,
    mixer: LightMixer,
}

impl Capture {
    fn matches(&self, frame: f64, opts: &PathTraceOptions, aliases: &BTreeMap<String, String>) -> bool {
        let PathTraceOptions {
            width,
            height,
            samples,
            glass_samples,
            max_bounces,
            seed,
            device,
            denoise,
            window,
            denoise_scale,
            view: _,
            exposure: _,
        } = self.opts;
        frame == self.frame
            && width == opts.width
            && height == opts.height
            && samples == opts.samples
            && glass_samples == opts.glass_samples
            && max_bounces == opts.max_bounces
            && seed == opts.seed
            && device == opts.device
            && denoise == opts.denoise
            && window == opts.window
            && denoise_scale == opts.denoise_scale
            && &self.aliases == aliases
            && self
                .sources
                .iter()
                .all(|(path, bytes)| read_source(path, bytes.len()).as_ref() == Some(bytes))
    }
}

fn read_source(path: &str, limit: usize) -> Option<Vec<u8>> {
    use std::io::Read;
    let file = fs::File::open(path).ok()?;
    let metadata = file.metadata().ok()?;
    if !metadata.is_file() || metadata.len() > limit as u64 {
        return None;
    }
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.take(limit as u64 + 1).read_to_end(&mut bytes).ok()?;
    (bytes.len() <= limit).then_some(bytes)
}

/// External files can change independently of scene edits. Match the
/// renderer's exact encoded-byte check, even when timestamps do not change.
/// Missing/unreadable assets and oversized snapshots disable reuse only.
fn sources(scene: &Scene) -> Option<Vec<(String, Vec<u8>)>> {
    let mut paths = BTreeSet::new();
    if let Some(path) = &scene.environment.hdri_path {
        paths.insert(path);
    }
    for map in scene.surface_image_maps() {
        // Host memory and file bytes have distinct lifetimes. Never key a
        // capture with in-memory images by a coincidentally named file.
        if scene.images.get(&map.path).is_some() {
            return None;
        }
        paths.insert(&map.path);
    }
    let mut remaining = 96 << 20;
    paths
        .into_iter()
        .map(|p| {
            let bytes = read_source(p, remaining)?;
            remaining -= bytes.len();
            Some((p.clone(), bytes))
        })
        .collect()
}

pub(super) fn relight(
    cache: &mut Option<Capture>,
    scene: &Scene,
    frame: f64,
    opts: &PathTraceOptions,
    args: &Value,
) -> Result<(ImageBuffer, Vec<String>, bool, f64), String> {
    let gains = args
        .get("gains")
        .map(parse_light_gains)
        .transpose()?
        .unwrap_or_default();
    let aliases: BTreeMap<String, String> = args
        .get("aliases")
        .map(|v| serde_json::from_value(v.clone()).map_err(|_| "aliases must map light names to group names"))
        .transpose()?
        .unwrap_or_default();
    let names = light_group_names(scene, &aliases)?;
    if let Some(name) = gains.keys().find(|k| !names.contains(k)) {
        return Err(format!(
            "unknown light group {name:?} (available: {})",
            names.join(", ")
        ));
    }
    let traced = cache.as_ref().is_none_or(|c| !c.matches(frame, opts, &aliases));
    if traced {
        *cache = None;
        let files = sources(scene);
        let ev = evaluate_frame(scene, frame);
        let mut mixer = LightMixer::new(render_hdr_grouped(scene, &ev, opts, &aliases)?);
        if let Some(sources) = files {
            *cache = Some(Capture {
                frame,
                opts: opts.clone(),
                aliases,
                sources,
                mixer,
            });
        } else {
            let t = Instant::now();
            let image = mixer.display(scene, &gains, opts.view, opts.exposure)?;
            return Ok((image, names, true, t.elapsed().as_secs_f64() * 1000.0));
        }
    }
    let t = Instant::now();
    let mixer = &mut cache.as_mut().expect("filled above").mixer;
    let image = mixer.display(scene, &gains, opts.view, opts.exposure)?;
    Ok((image, names, traced, t.elapsed().as_secs_f64() * 1000.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_visible_surfaces_and_the_camera_plate_invalidate_a_capture() {
        let mut session = neoblender_dsl::SceneSession::new();
        session.scene.images.insert("ink", 1, 1, vec![255; 4]).unwrap();
        session
            .eval_script(r#"a=cube(1)|mat("print",base_color_map="ink")"#, false)
            .unwrap();
        let scene = &mut session.scene;
        assert!(sources(scene).is_none());
        let ink = scene.image_maps().next().unwrap().clone();
        scene.objects.get_mut("a").unwrap().visible = false;
        assert_eq!(sources(scene), Some(vec![]));
        scene.environment.camera_background_map = Some(ink);
        assert!(sources(scene).is_none());
        scene.environment.camera_background_map = None;
        scene.objects.get_mut("a").unwrap().visible = true;
        assert!(sources(scene).is_none());
    }

    #[test]
    fn asset_checks_compare_content_and_limit_retention() {
        let p = std::env::temp_dir().join(format!("nb-relight-{}.bin", std::process::id()));
        let path = p.to_str().unwrap();
        let mut s = Scene::default();
        s.environment.hdri_path = Some(path.to_owned());
        fs::write(path, [1, 2, 3, 4]).unwrap();
        let before = sources(&s).unwrap();
        assert_eq!(read_source(path, 4).unwrap(), before[0].1);
        fs::write(path, [4, 3, 2, 1]).unwrap();
        assert_ne!(sources(&s).unwrap(), before);
        assert_eq!(read_source(path, 3), None);
        fs::remove_file(path).unwrap();
        assert!(sources(&s).is_none());
    }
}
