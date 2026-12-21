//! Lab only. Resolve the *same* indices attached to each compute encoder after the
//! trace fence. Never use a measured frame as a timing score.
use super::*;
use std::cell::RefCell;
use std::collections::BTreeMap;
const N: usize = 4096;
struct Frame {
    set: String,
    buf: Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>,
    tags: Vec<&'static str>,
}
thread_local! { static DATA: RefCell<Option<Frame>> = const { RefCell::new(None) }; }
pub(super) fn begin(dev: &ProtocolObject<dyn MTLDevice>) -> Result<(), String> {
    let Ok(request) = std::env::var("LAB_SET") else {
        return Ok(());
    };
    if !dev.supportsCounterSampling(MTLCounterSamplingPoint::AtStageBoundary) {
        return Err("no encoder sampling".into());
    }
    let sets = dev.counterSets().ok_or("no device counters")?;
    let s = sets
        .iter()
        .find(|x| x.name().to_string().to_lowercase().contains(&request))
        .ok_or("no such set")?;
    let desc = MTLCounterSampleBufferDescriptor::new();
    desc.setCounterSet(Some(&s));
    desc.setStorageMode(MTLStorageMode::Shared);
    unsafe {
        desc.setSampleCount(N);
    }
    let buf = dev
        .newCounterSampleBufferWithDescriptor_error(&desc)
        .map_err(|e| e.to_string())?;
    DATA.with(|v| {
        *v.borrow_mut() = Some(Frame {
            set: request,
            buf,
            tags: vec![],
        })
    });
    Ok(())
}
pub(super) fn encoder(
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    tag: &'static str,
) -> Result<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>, String> {
    DATA.with(|v| {
        let mut data = v.borrow_mut();
        let Some(frame) = data.as_mut() else {
            return cb.computeCommandEncoder().ok_or("compute".into());
        };
        let i = frame.tags.len() * 2;
        if i + 1 >= N {
            return Err("sample buffer full".into());
        }
        let d = MTLComputePassDescriptor::new();
        let a = unsafe { d.sampleBufferAttachments().objectAtIndexedSubscript(0) };
        a.setSampleBuffer(Some(&frame.buf));
        unsafe {
            a.setStartOfEncoderSampleIndex(i);
            a.setEndOfEncoderSampleIndex(i + 1);
        }
        frame.tags.push(tag);
        cb.computeCommandEncoderWithDescriptor(&d)
            .ok_or("counter encoder".into())
    })
}
pub(super) fn tag(stage: &'static str) {
    DATA.with(|v| {
        if let Some(f) = v.borrow_mut().as_mut() {
            *f.tags.last_mut().unwrap() = stage;
        }
    });
}
pub(super) fn finish() -> Result<(), String> {
    let Some(f) = DATA.with(|v| v.borrow_mut().take()) else {
        return Ok(());
    };
    let n = f.tags.len();
    if n == 0 {
        return Err("empty sample buffer".into());
    }
    let r = objc2_foundation::NSRange::new(0, 2 * n);
    let raw = unsafe { f.buf.resolveCounterRange(r) }
        .ok_or("counter resolve")?
        .to_vec();
    let stride = raw.len() / (2 * n);
    let index = match (f.set.as_str(), stride) {
        ("timestamp", 8) => 0,
        ("statistic", 64) => 7,
        ("stage", 48) => 0,
        _ => return Err(format!("unknown set {} with stride {stride}", f.set)),
    };
    if raw.len() != stride * 2 * n {
        return Err("wrong sample count".into());
    }
    let read = |i: usize| {
        let p = i * stride + index * 8;
        u64::from_ne_bytes(raw[p..p + 8].try_into().unwrap())
    };
    let mut totals = BTreeMap::new();
    for (i, k) in f.tags.iter().enumerate() {
        let a = read(2 * i);
        let b = read(2 * i + 1);
        let entry = totals.entry(k).or_insert((0u64, 0usize, 0usize));
        if b == u64::MAX || a > b {
            entry.2 += 1;
        } else {
            entry.0 += b - a;
            entry.1 += 1;
        }
    }
    for (tag, (sum, valid, invalid)) in totals {
        eprintln!("LAB counter {} {tag} {sum} {valid} {invalid}", f.set);
    }
    eprintln!("LAB end {n}");
    Ok(())
}
pub(super) fn pso(name: &str, p: &ProtocolObject<dyn MTLComputePipelineState>) {
    eprintln!(
        "LAB pso {name} width={} max={} threadgroup_bytes={}",
        p.threadExecutionWidth(),
        p.maxTotalThreadsPerThreadgroup(),
        p.staticThreadgroupMemoryLength()
    );
}
pub(super) fn buffer(name: &str, b: &ProtocolObject<dyn MTLBuffer>) {
    eprintln!(
        "LAB buffer {name} bytes={} allocated={} offset256={} storage={}",
        b.length(),
        MTLResource::allocatedSize(b),
        b.gpuAddress() % 256,
        b.storageMode().0
    );
}
