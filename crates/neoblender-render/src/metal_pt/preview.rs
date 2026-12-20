//! Optional local Metal archive for the first-frame runner. The key narrows
//! the search. Metal itself must still find the exact specialized pipeline.
use super::*;
use std::path::{Path, PathBuf};

pub(super) fn still_only() -> bool {
    std::env::var_os("NB_FIRST_FRAME_STILL").is_some()
}

fn path(device: &ProtocolObject<dyn MTLDevice>, flags: [bool; 9]) -> Option<PathBuf> {
    // Reference and unclamped sources must never populate the product archive.
    if crate::pathtracer::physics_unclamped() {
        return None;
    }
    let root = PathBuf::from(std::env::var_os("NB_FIRST_FRAME_ARCHIVE")?);
    if !root.is_absolute() {
        return None;
    }
    let modes = [
        still_only() as u8,
        neoblender_ir::envvar::var_os("METAL_SAFE_MATH").is_some() as u8,
    ];
    let key = fnv1a_128(&[SRC.as_bytes(), PRECOMPILED_LIB, &modes, &flags.map(u8::from)]);
    Some(root.join(format!("render-{:x}-{key:032x}.metallib", device.registryID())))
}

fn url(path: &Path) -> Option<Retained<NSURL>> {
    Some(NSURL::fileURLWithPath(&NSString::from_str(path.to_str()?)))
}

fn load(
    device: &ProtocolObject<dyn MTLDevice>,
    function: &ProtocolObject<dyn MTLFunction>,
    path: &Path,
) -> Option<Pso> {
    if !path.is_file() {
        return None;
    }
    let options = MTLBinaryArchiveDescriptor::new();
    options.setUrl(Some(&*url(path)?));
    let archive = device.newBinaryArchiveWithDescriptor_error(&options).ok()?;
    let desc = MTLComputePipelineDescriptor::new();
    desc.setComputeFunction(Some(function));
    desc.setBinaryArchives(Some(&NSArray::from_retained_slice(&[archive])));
    device
        .newComputePipelineStateWithDescriptor_options_reflection_error(
            &desc,
            MTLPipelineOption::FailOnBinaryArchiveMiss,
            None,
        )
        .ok()
}

fn store(
    device: &ProtocolObject<dyn MTLDevice>,
    function: &ProtocolObject<dyn MTLFunction>,
    path: &Path,
) -> Option<()> {
    let _timer = Stage::start("archive_write");
    let archive = device
        .newBinaryArchiveWithDescriptor_error(&MTLBinaryArchiveDescriptor::new())
        .ok()?;
    let desc = MTLComputePipelineDescriptor::new();
    desc.setComputeFunction(Some(function));
    archive.addComputePipelineFunctionsWithDescriptor_error(&desc).ok()?;
    std::fs::create_dir_all(path.parent()?).ok()?;
    // The in-process OnceLock admits one writer per specialization.
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    let result = archive.serializeToURL_error(&*url(&tmp)?).is_ok() && std::fs::rename(&tmp, path).is_ok();
    if !result {
        let _ = std::fs::remove_file(&tmp);
    }
    result.then_some(())
}

pub(super) fn pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    function: &ProtocolObject<dyn MTLFunction>,
    flags: [bool; 9],
) -> Option<Pso> {
    let path = path(device, flags)?;
    if let Some(pso) = load(device, function, &path) {
        if timing() {
            eprintln!("NB_STAGE archive_hit 1");
        }
        return Some(pso);
    }
    if timing() {
        eprintln!("NB_STAGE archive_miss 1");
    }
    if store(device, function, &path).is_none() {
        eprintln!("Metal preview archive unavailable, falling back to normal compilation");
    }
    None
}
