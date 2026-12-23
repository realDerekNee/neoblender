//! Process independent cache for a complete instanced pipeline family. A
//! source key only locates the file. Metal still checks the actual descriptors,
//! the driver ABI and every specialized entry point before we claim a hit.
use super::*;
use objc2_foundation::NSURL;
use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

type Pipes = BTreeMap<&'static str, Obj<dyn MTLComputePipelineState>>;
type Archive = Obj<dyn MTLBinaryArchive>;

fn directory() -> Option<PathBuf> {
    match std::env::var_os("NB_INSTANCED_ARCHIVES") {
        Some(s) if s.is_empty() => None,
        Some(s) => Some(PathBuf::from(s)),
        None => Some(PathBuf::from(std::env::var_os("HOME")?).join("Library/Caches/NeoBlender/instanced-v1")),
    }
}

fn url(path: &Path) -> Result<Retained<NSURL>> {
    Ok(NSURL::fileURLWithPath(&NSString::from_str(
        path.to_str().ok_or("archive path")?,
    )))
}

fn open(device: &ProtocolObject<dyn MTLDevice>, path: Option<&Path>) -> Result<Archive> {
    let desc = MTLBinaryArchiveDescriptor::new();
    if let Some(path) = path {
        desc.setUrl(Some(&*url(path)?));
    }
    device
        .newBinaryArchiveWithDescriptor_error(&desc)
        .map_err(|e| e.localizedDescription().to_string())
}

fn publish(archive: &Archive, path: &Path) -> Result<()> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    fs::create_dir_all(path.parent().ok_or("cache directory")?).map_err(|e| e.to_string())?;
    let tmp = path.with_extension(format!(
        "{}-{}.part",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let saved = archive
        .serializeToURL_error(&*url(&tmp)?)
        .map_err(|e| e.localizedDescription().to_string())
        .and_then(|_| fs::rename(&tmp, path).map_err(|e| e.to_string()));
    if saved.is_err() {
        let _ = fs::remove_file(tmp);
    }
    saved
}

pub(super) fn compile(
    device: &ProtocolObject<dyn MTLDevice>,
    source: &str,
    names: &[&'static str],
) -> Result<(Pipes, Value)> {
    let start = Instant::now();
    let ms = || 1000. * start.elapsed().as_secs_f64();
    let key = format!(
        "{:016x}-{:032x}",
        device.registryID(),
        crate::metal_pt::fnv1a_128(&[source.as_bytes(), names.join(",").as_bytes()])
    );
    let path = directory().map(|dir| dir.join(format!("{key}.metalarc")));
    let lib = device
        .newLibraryWithSource_options_error(&NSString::from_str(source), None)
        .map_err(|e| e.localizedDescription().to_string())?;
    let mut functions = vec![];
    for &name in names {
        let f = lib
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or_else(|| format!("missing {name}"))?;
        functions.push((name, f));
    }
    let ir_ms = ms();
    let descriptor = |f: &ProtocolObject<dyn MTLFunction>| {
        let desc = MTLComputePipelineDescriptor::new();
        desc.setComputeFunction(Some(f));
        desc
    };
    let build = |archive: Option<&Archive>| -> Result<Pipes> {
        let mut pipes = Pipes::new();
        for (name, f) in &functions {
            let desc = descriptor(f);
            let options = if let Some(a) = archive {
                desc.setBinaryArchives(Some(&NSArray::from_slice(&[&**a])));
                MTLPipelineOption::FailOnBinaryArchiveMiss
            } else {
                MTLPipelineOption::empty()
            };
            let pso = device
                .newComputePipelineStateWithDescriptor_options_reflection_error(&desc, options, None)
                .map_err(|e| format!("{name} {}", e.localizedDescription()))?;
            pipes.insert(*name, pso);
        }
        Ok(pipes)
    };
    let mut status = "disabled";
    let mut reason = Vec::new();
    let mut pipes = None;
    let mut write_ms = 0.;
    if let Some(path) = &path {
        status = "empty";
        if path.is_file() {
            match open(device, Some(path)).and_then(|a| build(Some(&a))) {
                Ok(p) => {
                    pipes = Some(p);
                    status = "hit";
                }
                Err(e) => {
                    reason.push(e);
                    status = "stale";
                }
            }
        }
        if pipes.is_none() {
            // Harvest once, then instantiate from that same archive. On an
            // unsupported driver or an unwritable cache rendering still works.
            let harvest = || -> Result<Archive> {
                let a = open(device, None)?;
                for (_, f) in &functions {
                    a.addComputePipelineFunctionsWithDescriptor_error(&descriptor(f))
                        .map_err(|e| e.localizedDescription().to_string())?;
                }
                Ok(a)
            };
            match harvest().and_then(|a| Ok((build(Some(&a))?, a))) {
                Ok((p, a)) => {
                    pipes = Some(p);
                    let before = ms();
                    if let Err(e) = publish(&a, path) {
                        reason.push(e);
                    }
                    write_ms = ms() - before;
                }
                Err(e) => reason.push(e),
            }
        }
    }
    let fallback = pipes.is_none();
    let pipes = match pipes {
        Some(p) => p,
        None => build(None)?,
    };
    let size = path.as_ref().and_then(|p| fs::metadata(p).ok()).map(|m| m.len());
    Ok((
        pipes,
        json!({"status":status,"key":key,"entries":names,"bytes":size,"ir_ms":ir_ms,"write_ms":write_ms,"total_ms":ms(),"fallback":fallback,"errors":reason}),
    ))
}
