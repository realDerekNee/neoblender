//! Intel Open Image Denoise, loaded at run time (no link-time dependency).
//!
//! Blender ships OIDN 2.x (CPU + Metal devices) and so does the `bpy` wheel, so on any machine that can
//! run the `.blend` bridge the same denoiser Cycles uses is available. The library is `dlopen`ed from
//! `$HB_OIDN_LIB`, the bundled Blender.app, or the project's `.venv-bpy` wheel. When it cannot be found,
//! callers fall back to the built-in A-Trous filter. GPU renders at preview sample counts run the same network
//! (OIDN's "fast" weights) as Metal compute kernels instead (`metal_nn.rs`); `HB_DENOISER=oidn` keeps OIDN.
//!
//! Prefilter: "Fast" by default (albedo/normal passed as-is, `cleanAux = false`). Cycles defaults to
//! "Accurate" (denoise the guides first); on the showcase scenes at 24 spp both give the same PSNR against a
//! 1024 spp Cycles reference while Fast is ~6x cheaper (180 ms vs 1.2 s at 640x480 on CPU), so it is the
//! default. `HB_OIDN_PREFILTER=accurate` restores Cycles' behaviour. Network: "fast" for <= 64 spp
//! (~85 ms, same PSNR as "high" on the showcase scenes), OIDN's "high" above; `HB_OIDN_QUALITY=fast|balanced|high`
//! overrides, `HB_OIDN_DEVICE=metal` tries the GPU device (slow to initialise per process).

#[path = "still_band.rs"]
mod still_band;
mod tiles;

#[cfg(all(target_os = "macos", feature = "bench-oidn-commands"))]
pub(crate) mod commands {
    use objc2::runtime::ProtocolObject;
    use objc2_metal::MTLCommandBuffer;
    use std::ffi::c_void;
    use std::sync::Once;

    extern "C" {
        fn nb_oidn_watch_buffer(example: *const c_void);
        fn nb_oidn_window_begin() -> *mut c_void;
        fn nb_oidn_window_end(handle: *mut c_void);
    }

    pub(crate) fn install(cb: &ProtocolObject<dyn MTLCommandBuffer>) {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| {
            if neoblender_ir::envvar::var("OIDN_VERIFY_GUIDES").as_deref() == Ok("1") {
                // SAFETY: the buffer is live for class lookup. No object pointer is retained.
                unsafe { nb_oidn_watch_buffer(std::ptr::from_ref(cb).cast()) }
            }
        });
    }

    pub(super) struct Window(*mut c_void);

    impl Window {
        pub(super) fn begin() -> Self {
            // SAFETY: private handle released once on all exit paths, including OIDN errors.
            Self(unsafe { nb_oidn_window_begin() })
        }
    }

    impl Drop for Window {
        fn drop(&mut self) {
            // SAFETY: the observer owns the handle until the last callback has returned.
            unsafe { nb_oidn_window_end(self.0) }
        }
    }
}

use std::ffi::{c_char, c_void, CStr, CString};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

#[cfg(not(windows))]
extern "C" {
    fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

// Windows: the same two calls through kernel32 (the flags are ignored).
#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(filename: *const c_char) -> *mut c_void;
    fn GetProcAddress(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}
#[cfg(windows)]
unsafe fn dlopen(filename: *const c_char, _flag: i32) -> *mut c_void {
    LoadLibraryA(filename)
}
#[cfg(windows)]
unsafe fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void {
    GetProcAddress(handle, symbol)
}

const RTLD_NOW: i32 = 0x2;
// RTLD_LOCAL differs per platform: 0x4 on macOS, 0 on Linux (where 0x4 is RTLD_NOLOAD, which made every dlopen of a
// not-yet-loaded OIDN fail and the CPU path fall back to A-Trous). Unused on Windows.
#[cfg(target_vendor = "apple")]
const RTLD_LOCAL: i32 = 0x4;
#[cfg(not(target_vendor = "apple"))]
const RTLD_LOCAL: i32 = 0;
const OIDN_FORMAT_FLOAT3: i32 = 3;
const OIDN_DEVICE_TYPE_DEFAULT: i32 = 0;
const OIDN_DEVICE_TYPE_CPU: i32 = 1;
const OIDN_DEVICE_TYPE_METAL: i32 = 5;

type Handle = *mut c_void;

type DeviceCall = unsafe extern "C" fn(Handle);

#[allow(non_snake_case)]
struct Api {
    oidnNewDevice: unsafe extern "C" fn(i32) -> Handle,
    oidnCommitDevice: unsafe extern "C" fn(Handle),
    #[cfg(target_os = "macos")]
    oidnNewMetalDevice: Option<unsafe extern "C" fn(*const *mut c_void, i32) -> Handle>,
    oidnGetDeviceError: unsafe extern "C" fn(Handle, *mut *const c_char) -> i32,
    oidnNewBuffer: unsafe extern "C" fn(Handle, usize) -> Handle,
    oidnWriteBuffer: unsafe extern "C" fn(Handle, usize, usize, *const c_void),
    oidnReadBuffer: unsafe extern "C" fn(Handle, usize, usize, *mut c_void),
    oidnReleaseBuffer: unsafe extern "C" fn(Handle),
    oidnNewFilter: unsafe extern "C" fn(Handle, *const c_char) -> Handle,
    oidnSetFilterImage: unsafe extern "C" fn(Handle, *const c_char, Handle, i32, usize, usize, usize, usize, usize),
    oidnSetFilterBool: unsafe extern "C" fn(Handle, *const c_char, bool),
    oidnSetFilterInt: unsafe extern "C" fn(Handle, *const c_char, i32),
    /// Optional: only a fixed `inputScale` (region renders) needs it.
    oidnSetFilterFloat: Option<unsafe extern "C" fn(Handle, *const c_char, f32)>,
    oidnCommitFilter: unsafe extern "C" fn(Handle),
    oidnExecuteFilter: DeviceCall,
    // Optional pair. Do not queue any filter without a device fence.
    queued_filters: Option<(DeviceCall, DeviceCall)>,
    oidnReleaseFilter: unsafe extern "C" fn(Handle),
}

unsafe impl Send for Api {}
unsafe impl Sync for Api {}

struct Device {
    api: &'static Api,
    dev: Handle,
    kind: &'static str,
    /// Most recently used last; a few sizes are kept so alternating sizes do not recommit filters.
    plans: Vec<Plan>,
    // Only an admission hint. Never substitute this for checking both inputs.
    still_seed: Option<u64>,
}
unsafe impl Send for Device {}

fn candidate_libs() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Ok(p) = neoblender_ir::envvar::var("OIDN_LIB") {
        v.push(PathBuf::from(p));
    }
    v.push(PathBuf::from(
        "/Applications/Blender.app/Contents/Resources/lib/libOpenImageDenoise.dylib",
    ));
    if let Ok(exe) = std::env::current_exe() {
        // target/release/neoblender -> project root
        for anc in exe.ancestors().skip(1).take(4) {
            let venv = anc.join(".venv-bpy/lib");
            if let Ok(rd) = std::fs::read_dir(&venv) {
                for e in rd.flatten() {
                    v.push(e.path().join("site-packages/bpy/lib/libOpenImageDenoise.dylib"));
                }
            }
        }
    }
    // The OIDN Blender ships next to the binary the bridge uses (Linux tarball / Windows install).
    for var in ["NEOBLENDER_BLENDER", "HYPERBLEND_BLENDER"] {
        if let Some(dir) = std::env::var_os(var).and_then(|b| PathBuf::from(b).parent().map(PathBuf::from)) {
            v.push(dir.join("lib/libOpenImageDenoise.so.2"));
            v.push(dir.join("blender.shared/OpenImageDenoise.dll"));
            v.push(dir.join("OpenImageDenoise.dll"));
        }
    }
    v.push(PathBuf::from("/usr/local/lib/libOpenImageDenoise.dylib"));
    v.push(PathBuf::from("/opt/homebrew/lib/libOpenImageDenoise.dylib"));
    v
}

fn load_api() -> Option<Api> {
    if neoblender_ir::envvar::var("OIDN")
        .map(|v| v == "0" || v.eq_ignore_ascii_case("off"))
        .unwrap_or(false)
    {
        return None;
    }
    for path in candidate_libs() {
        if !path.is_file() {
            continue;
        }
        let c = CString::new(path.to_string_lossy().as_bytes()).ok()?;
        let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if h.is_null() {
            continue;
        }
        macro_rules! sym {
            ($name:ident) => {{
                let n = CString::new(stringify!($name)).unwrap();
                let p = unsafe { dlsym(h, n.as_ptr()) };
                if p.is_null() {
                    continue;
                }
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        return Some(Api {
            oidnNewDevice: sym!(oidnNewDevice),
            oidnCommitDevice: sym!(oidnCommitDevice),
            #[cfg(target_os = "macos")]
            oidnNewMetalDevice: {
                let n = CString::new("oidnNewMetalDevice").unwrap();
                let p = unsafe { dlsym(h, n.as_ptr()) };
                (!p.is_null()).then(|| unsafe {
                    std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*const *mut c_void, i32) -> Handle>(p)
                })
            },
            oidnGetDeviceError: sym!(oidnGetDeviceError),
            oidnNewBuffer: sym!(oidnNewBuffer),
            oidnWriteBuffer: sym!(oidnWriteBuffer),
            oidnReadBuffer: sym!(oidnReadBuffer),
            oidnReleaseBuffer: sym!(oidnReleaseBuffer),
            oidnNewFilter: sym!(oidnNewFilter),
            oidnSetFilterImage: sym!(oidnSetFilterImage),
            oidnSetFilterBool: sym!(oidnSetFilterBool),
            oidnSetFilterInt: sym!(oidnSetFilterInt),
            oidnSetFilterFloat: {
                let n = CString::new("oidnSetFilterFloat").unwrap();
                let p = unsafe { dlsym(h, n.as_ptr()) };
                (!p.is_null()).then(|| unsafe {
                    std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Handle, *const c_char, f32)>(p)
                })
            },
            oidnCommitFilter: sym!(oidnCommitFilter),
            oidnExecuteFilter: sym!(oidnExecuteFilter),
            queued_filters: {
                let optional = |name: &CStr| {
                    // SAFETY: the two optional OIDN functions both have
                    // signature void(opaque_handle). The library is pinned.
                    let p = unsafe { dlsym(h, name.as_ptr()) };
                    (!p.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, DeviceCall>(p) })
                };
                optional(c"oidnExecuteFilterAsync").zip(optional(c"oidnSyncDevice"))
            },
            oidnReleaseFilter: sym!(oidnReleaseFilter),
        });
    }
    None
}

fn api() -> Option<&'static Api> {
    static API: OnceLock<Option<Api>> = OnceLock::new();
    API.get_or_init(load_api).as_ref()
}

fn new_device(api: &'static Api, ty: i32, kind: &'static str) -> Option<Mutex<Device>> {
    let dev = unsafe { (api.oidnNewDevice)(ty) };
    finish_device(api, dev, kind)
}

fn finish_device(api: &'static Api, dev: Handle, kind: &'static str) -> Option<Mutex<Device>> {
    if dev.is_null() {
        return None;
    }
    unsafe { (api.oidnCommitDevice)(dev) };
    let mut msg: *const c_char = std::ptr::null();
    if unsafe { (api.oidnGetDeviceError)(dev, &mut msg) } != 0 {
        return None;
    }
    Some(Mutex::new(Device {
        api,
        dev,
        kind,
        plans: Vec::new(),
        still_seed: None,
    }))
}

fn device() -> Option<&'static Mutex<Device>> {
    static DEV: OnceLock<Option<Mutex<Device>>> = OnceLock::new();
    DEV.get_or_init(|| {
        let pref = neoblender_ir::envvar::var("OIDN_DEVICE")
            .unwrap_or_default()
            .to_ascii_lowercase();
        let requested_metal = matches!(pref.as_str(), "metal" | "gpu");
        let Some(api) = api() else {
            if requested_metal {
                eprintln!("nb: requested OIDN Metal unavailable, could not load OIDN");
            }
            return None;
        };
        // OIDN can open its own device even if the tracer has no Metal
        // queue. Honor the process opt-out before querying it.
        #[cfg(target_os = "macos")]
        if crate::metal_pt::disabled() {
            if requested_metal {
                eprintln!("nb: requested OIDN Metal disabled, using CPU OIDN");
            }
            return new_device(api, OIDN_DEVICE_TYPE_CPU, "cpu");
        }
        if requested_metal {
            return new_device(api, OIDN_DEVICE_TYPE_METAL, "metal").or_else(|| {
                eprintln!("nb: OIDN Metal unavailable, using CPU OIDN");
                new_device(api, OIDN_DEVICE_TYPE_CPU, "cpu")
            });
        }
        let order: Vec<(i32, &'static str)> = match pref.as_str() {
            "cpu" => vec![(OIDN_DEVICE_TYPE_CPU, "cpu")],
            "default" => vec![(OIDN_DEVICE_TYPE_DEFAULT, "default")],
            _ => vec![(OIDN_DEVICE_TYPE_CPU, "cpu"), (OIDN_DEVICE_TYPE_DEFAULT, "default")],
        };
        order.into_iter().find_map(|(ty, kind)| new_device(api, ty, kind))
    })
    .as_ref()
}

/// Which OIDN device is in use (`None` when OIDN is unavailable).
pub fn device_kind() -> Option<&'static str> {
    device().map(|d| d.lock().map(|g| g.kind).unwrap_or("?"))
}

// ---------------------------------------------------------------------------------------------
// GPU assist for long-running processes
// ---------------------------------------------------------------------------------------------
//
// OIDN's Metal device denoises 640x480 in ~23 ms (CPU: ~75 ms, bound by the matrix unit, not by
// cores), but compiling its kernels for an image size costs 0.15-2.4 s per size and process. A one-shot
// CLI run can never win that back, so it stays on the CPU. A persistent process (MCP / HTTP server)
// enables the assist: a new size is denoised on the CPU while a background thread builds and warms the
// Metal plan; once that is ready, renders at that size use the GPU.

static GPU_ASSIST: AtomicBool = AtomicBool::new(false);

/// Let denoising move to OIDN's Metal device per image size once its plan has been built in the
/// background (never blocks a render). For long-running processes; no effect when `HB_OIDN_DEVICE` is set.
pub fn enable_gpu_assist() {
    if neoblender_ir::envvar::var_os("OIDN_DEVICE").is_none() {
        GPU_ASSIST.store(true, Ordering::Relaxed);
    }
}

/// Back to the one-shot default: every render denoises on OIDN's primary device again.
pub fn disable_gpu_assist() {
    GPU_ASSIST.store(false, Ordering::Relaxed);
}

fn gpu_device() -> Option<&'static Mutex<Device>> {
    #[cfg(target_os = "macos")]
    if crate::metal_pt::disabled() {
        return None;
    }
    static DEV: OnceLock<Option<Mutex<Device>>> = OnceLock::new();
    DEV.get_or_init(|| {
        let api = api()?;
        // Share the path tracer's command queue when it exists, so both run as one GPU workload.
        #[cfg(target_os = "macos")]
        if neoblender_ir::envvar::var_os("OIDN_OWN_QUEUE").is_none() {
            if let (Some(f), Some(q)) = (api.oidnNewMetalDevice, crate::metal_pt::queue_ptr()) {
                let dev = unsafe { f(&q, 1) };
                if let Some(d) = finish_device(api, dev, "metal") {
                    return Some(d);
                }
            }
        }
        new_device(api, OIDN_DEVICE_TYPE_METAL, "metal")
    })
    .as_ref()
}

// The colour network's cleanAux contract and the prefilter plan must be
// keyed together. Switching a request cannot reuse an incompatible plan.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Guides {
    Noisy,
    Prefilter,
    BalancedPrefilter,
    BalancedAlbedo,
    Joint,
    Clean,
}
// Full-width diagnostic for textured stills with no compressible margins.
// Preserve the original dimensions, radiance and exposure in the RT plan.
fn full_joint(key: Key, policy: crate::pathtracer::OidnDevice, network: Option<&str>) -> Option<Key> {
    if policy != crate::pathtracer::OidnDevice::PreferMetalPacked
        || network != Some("joint-full")
        || !matches!(key, (_, _, 6, Guides::Prefilter, true, true, _))
    {
        return None;
    }
    let mut full = key;
    full.3 = Guides::Joint;
    Some(full)
}

#[test]
fn full_joint_requires_two_guides_and_preserves_exposure() {
    use crate::pathtracer::OidnDevice::*;
    let key = (1920, 1080, 6, Guides::Prefilter, true, true, Some(0.5f32.to_bits()));
    let plan = full_joint(key, PreferMetalPacked, Some("joint-full")).unwrap();
    assert!(plan.3 == Guides::Joint && plan.0 == key.0 && plan.1 == key.1 && plan.6 == key.6);
    assert!(full_joint(key, PreferMetalPacked, Some("joint")).is_none());
    assert!(full_joint(key, PreferMetal, Some("joint-full")).is_none());
    let mut missing = key;
    missing.5 = false;
    assert!(full_joint(missing, PreferMetalPacked, Some("joint-full")).is_none());
}

// Only the packed high-quality still plan for glass is eligible.
// Never change editing, full-frame fallback, explicit or CPU plans.
fn packed_guides(guides: Guides, request: Option<&str>) -> Guides {
    match (guides, request) {
        (Guides::BalancedPrefilter, Some("albedo")) => Guides::BalancedAlbedo,
        _ => guides,
    }
}

// The packed experiment runs a single RT filter. The unfiltered guides
// must be declared noisy. Never reuse the clean-aux plan or change a
// full-frame fallback's network. Keep the network in both cache key and
// public render statistics.
fn packed_network(request: Option<&str>) -> Option<(i32, &'static str)> {
    match request {
        Some("fast") => Some((4, "oidn-packed-fast-metal")),
        Some("balanced") => Some((5, "oidn-packed-balanced-metal")),
        Some("high") => Some((6, "oidn-packed-high-metal")),
        _ => None,
    }
}

// Resolve only a copy of the full-frame plan. A missing band, an incompatible
// exposure or a failed packed filter must leave the original plan untouched.
fn packed_plan(
    mut key: Key,
    width: usize,
    policy: crate::pathtracer::OidnDevice,
    glass_aux: Option<&str>,
    network: Option<&str>,
) -> (Key, &'static str) {
    use crate::pathtracer::OidnDevice;
    key.0 = width;
    key.3 = packed_guides(key.3, glass_aux);
    key.6 = Some(1.0_f32.to_bits());
    let mut backend = "metal";
    if policy == OidnDevice::PreferMetalAlbedo {
        key.3 = Guides::BalancedAlbedo;
        backend = "oidn-packed-albedo-metal";
    } else if policy == OidnDevice::PreferMetalPacked {
        if network == Some("joint") {
            // Local joint prefilter on both auxiliary planes. A separate
            // branch keeps raw guides on the noisy-input network.
            key.2 = 6;
            key.3 = Guides::Joint;
            backend = "oidn-packed-joint-metal";
        } else if let Some((quality, name)) = packed_network(network) {
            key.2 = quality;
            key.3 = Guides::Noisy;
            backend = name;
        }
    }
    (key, backend)
}

#[test]
fn packed_albedo_is_an_explicit_two_input_plan_with_an_accurate_fallback() {
    use crate::pathtracer::OidnDevice::*;
    let base: Key = (1280, 720, 6, Guides::Prefilter, true, true, None);
    for net in [None, Some("high"), Some("fast")] {
        let (plan, label) = packed_plan(base, 448, PreferMetalAlbedo, None, net);
        assert_eq!(label, "oidn-packed-albedo-metal");
        assert!(plan == (448, 720, 6, Guides::BalancedAlbedo, true, true, Some(1.0_f32.to_bits())));
        assert!(plan.3.prefilter(false) && !plan.3.prefilter(true));
        let (regular, _) = packed_plan(base, 448, PreferMetalPacked, Some("albedo"), net);
        assert!(regular.3 != plan.3);
        assert!(base.3 == Guides::Prefilter && base.0 == 1280 && base.6.is_none());
    }
}

#[test]
fn packed_joint_keeps_quality_and_the_ordinary_prefilter_fallback() {
    use crate::pathtracer::OidnDevice::*;
    let key: Key = (1280, 720, 6, Guides::Prefilter, true, true, None);
    let (plan, label) = packed_plan(key, 400, PreferMetalPacked, None, Some("joint"));
    assert_eq!(label, "oidn-packed-joint-metal");
    assert!(plan.2 == 6 && plan.3 == Guides::Joint && key.3 == Guides::Prefilter);
    assert!(!plan.3.prefilter(false) && !plan.3.prefilter(true));
    let (other, label) = packed_plan(key, 400, PreferMetalAlbedo, None, Some("joint"));
    assert!(other.3 == Guides::BalancedAlbedo && label == "oidn-packed-albedo-metal");
}

#[test]
fn packed_experiments_keep_unrequested_networks_and_identify_actual_backend() {
    for key in [None, Some(""), Some("default"), Some("0")] {
        assert_eq!(packed_network(key), None);
    }
    for (key, q) in [("fast", 4), ("balanced", 5), ("high", 6)] {
        let (quality, name) = packed_network(Some(key)).unwrap();
        assert_eq!(q, quality);
        assert!(name.contains(key) && name.ends_with("-metal"));
    }
    assert!(!Guides::Noisy.prefilter(false) && !Guides::Noisy.prefilter(true));
}

impl Guides {
    fn prefilter(self, normal: bool) -> bool {
        match self {
            Self::Prefilter | Self::BalancedPrefilter => true,
            Self::BalancedAlbedo => !normal,
            Self::Noisy | Self::Clean | Self::Joint => false,
        }
    }
}

#[test]
fn packed_glass_keeps_both_inputs_but_can_skip_one_network() {
    use Guides::*;
    for mode in [Prefilter, Noisy, Clean, BalancedPrefilter] {
        assert!(packed_guides(mode, None) == mode);
        assert!(packed_guides(mode, Some("other")) == mode);
        let selected = packed_guides(mode, Some("albedo"));
        assert_eq!(selected != mode, mode == BalancedPrefilter);
        assert_eq!(selected.prefilter(false), mode.prefilter(false));
        assert_eq!(selected.prefilter(true), mode == Prefilter);
    }
    assert!(BalancedPrefilter.prefilter(true));
    assert!(BalancedAlbedo.prefilter(false));
}

/// (width, height, quality, guide policy, albedo, normal, fixed input scale as f32 bits)
type Key = (usize, usize, i32, Guides, bool, bool, Option<u32>);
static BUILDING: Mutex<Vec<Key>> = Mutex::new(Vec::new());

/// Build + warm a Metal plan for `key` on a background thread (at most one per key).
fn spawn_gpu_build(key: Key) {
    {
        let Ok(mut b) = BUILDING.lock() else { return };
        if b.contains(&key) {
            return;
        }
        b.push(key);
    }
    std::thread::spawn(move || {
        if let Some(gd) = gpu_device() {
            if let Ok(mut d) = gd.lock() {
                if !d.plans.iter().any(|plan| plan.key == key) {
                    // Every window of a tiled plan uses the same three compiled
                    // filters. Warm one window while retaining the full film key.
                    let (w, h) = tiles::Layout::new(d.kind, key).map_or((key.0, key.1), |layout| layout.shape());
                    let zero = vec![[0.0f32; 3]; w * h];
                    let aux = key.4.then_some(&zero[..]);
                    let nrm = key.5.then_some(&zero[..]);
                    // SAFETY: the device mutex is held and each input spans
                    // exactly the filter's physical buffer dimensions.
                    if unsafe { execute_plan(&mut d, false, key, &zero, aux, nrm, Execution::Warm) }.is_none() {
                        eprintln!("nb: OIDN Metal GPU failed during warmup");
                    }
                }
            }
        }
        if let Ok(mut b) = BUILDING.lock() {
            b.retain(|k| *k != key);
        }
    });
}

fn as_bytes(v: &[[f32; 3]]) -> (*const c_void, usize) {
    (v.as_ptr() as *const c_void, std::mem::size_of_val(v))
}

/// Buffers + committed filters for one image configuration. Committing an OIDN filter is the expensive
/// part (network setup; on GPU devices kernel compilation), so a persistent process (MCP / HTTP server,
/// MP4 frames) reuses the plan while the size and settings stay the same and only re-uploads pixels.
struct Plan {
    key: Key,
    // The key always identifies the full frame. Only the device buffers
    // and filter descriptors are local to a window.
    tiles: Option<tiles::Layout>,
    color: Handle,
    albedo: Option<Handle>,
    normal: Option<Handle>,
    output: Handle,
    /// prefilters (Accurate mode) first, main filter last
    filters: Vec<Handle>,
    guides: Option<GuideSnapshot>,
}
unsafe impl Send for Plan {}

// A full-frame plan retains its filtered planes on the device. A tiled
// plan only owns one window there, so keep its stitched planes together
// with the exact input snapshot and evict them as one unit.
struct GuideSnapshot {
    raw: GuideInputs,
    clean: Option<GuideInputs>,
}

impl GuideSnapshot {
    fn matches(&self, albedo: &[[f32; 3]], normal: &[[f32; 3]], tiled: bool) -> bool {
        (!tiled || self.clean.is_some()) && self.raw.matches(albedo, normal)
    }
}

struct GuideInputs {
    albedo: Vec<[f32; 3]>,
    normal: Vec<[f32; 3]>,
}

impl GuideInputs {
    fn matches(&self, albedo: &[[f32; 3]], normal: &[[f32; 3]]) -> bool {
        let same = |a: &[[f32; 3]], b: &[[f32; 3]]| {
            a.len() == b.len()
                && a.iter()
                    .flatten()
                    .zip(b.iter().flatten())
                    .all(|(x, y)| x.to_bits() == y.to_bits())
        };
        same(&self.albedo, albedo) && same(&self.normal, normal)
    }
}

#[cfg(test)]
#[test]
fn exact_relight_guides_only() {
    let a = [[0., 0.5, 0.25]];
    let b = [[0., 1., 0.]];
    let stored = GuideInputs {
        albedo: a.to_vec(),
        normal: b.to_vec(),
    };
    assert!(stored.matches(&a, &b));
    assert!(!stored.matches(&a, &[]));
    assert!(!stored.matches(&a, &[[-0., 1., 0.]]));
    assert!(!stored.matches(&[[0., 0.5, f32::from_bits(0.25f32.to_bits() + 1)]], &b));
}

#[test]
fn tiled_relight_requires_stitched_outputs_and_bit_exact_inputs() {
    let mut a = [[0.5; 3]; 2];
    let mut n = [[0., 0., 1.]; 2];
    let guide = || GuideInputs {
        albedo: a.to_vec(),
        normal: n.to_vec(),
    };
    let mut snapshot = GuideSnapshot {
        raw: guide(),
        clean: None,
    };
    assert!(snapshot.matches(&a, &n, false));
    assert!(!snapshot.matches(&a, &n, true));
    snapshot.clean = Some(guide());
    assert!(snapshot.matches(&a, &n, true));
    n[1][0] = -0.;
    assert!(!snapshot.matches(&a, &n, true));
    n[1][0] = 0.;
    a[0][2] = f32::from_bits(0.5f32.to_bits() + 1);
    assert!(!snapshot.matches(&a, &n, true));
}

impl Plan {
    unsafe fn release(self, api: &Api) {
        for f in self.filters {
            (api.oidnReleaseFilter)(f);
        }
        for b in [Some(self.color), self.albedo, self.normal, Some(self.output)]
            .into_iter()
            .flatten()
        {
            (api.oidnReleaseBuffer)(b);
        }
    }

    unsafe fn build(api: &Api, dev: Handle, key: Key, kind: &str) -> Option<Plan> {
        let (w, h, quality, guides, has_alb, has_nrm, input_scale) = key;
        let tiles = tiles::Layout::new(kind, key);
        if tiles.is_some() && api.oidnSetFilterFloat.is_none() {
            eprintln!("nb: OIDN Metal tiles require inputScale support");
            return None;
        }
        let (w, h) = tiles.as_ref().map_or((w, h), tiles::Layout::shape);
        let bytes = w * h * 12;
        let c = |s: &str| CString::new(s).unwrap();
        let (c_color, c_albedo, c_normal, c_output) = (c("color"), c("albedo"), c("normal"), c("output"));
        let (c_hdr, c_clean, c_rt, c_quality) = (c("hdr"), c("cleanAux"), c("RT"), c("quality"));
        let new_buf = || {
            let b = (api.oidnNewBuffer)(dev, bytes);
            (!b.is_null()).then_some(b)
        };
        let mut plan = Plan {
            key,
            tiles,
            color: new_buf()?,
            albedo: None,
            normal: None,
            output: std::ptr::null_mut(),
            filters: Vec::new(),
            guides: None,
        };
        let ok = (|| {
            plan.output = new_buf()?;
            if has_alb {
                plan.albedo = Some(new_buf()?);
                if has_nrm {
                    plan.normal = Some(new_buf()?);
                }
            }
            let set_quality = |f: Handle| {
                if quality != 0 {
                    (api.oidnSetFilterInt)(f, c_quality.as_ptr(), quality);
                }
            };
            for (name, buf, normal) in [(&c_albedo, plan.albedo, false), (&c_normal, plan.normal, true)] {
                if guides.prefilter(normal) {
                    let Some(buf) = buf else { continue };
                    let f = (api.oidnNewFilter)(dev, c_rt.as_ptr());
                    if f.is_null() {
                        return None;
                    }
                    plan.filters.push(f);
                    (api.oidnSetFilterImage)(f, name.as_ptr(), buf, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
                    (api.oidnSetFilterImage)(f, c_output.as_ptr(), buf, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
                    if guides != Guides::Prefilter {
                        // Only the requested auxiliary RT filters use OIDN balanced.
                        // The colour network keeps the request's quality.
                        (api.oidnSetFilterInt)(f, c_quality.as_ptr(), 5);
                    } else {
                        set_quality(f);
                    }
                    (api.oidnCommitFilter)(f);
                }
            }
            let f = (api.oidnNewFilter)(dev, c_rt.as_ptr());
            if f.is_null() {
                return None;
            }
            plan.filters.push(f);
            (api.oidnSetFilterImage)(f, c_color.as_ptr(), plan.color, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            if let Some(b) = plan.albedo {
                (api.oidnSetFilterImage)(f, c_albedo.as_ptr(), b, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            }
            if let Some(b) = plan.normal {
                (api.oidnSetFilterImage)(f, c_normal.as_ptr(), b, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            }
            (api.oidnSetFilterImage)(f, c_output.as_ptr(), plan.output, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            (api.oidnSetFilterBool)(f, c_hdr.as_ptr(), true);
            (api.oidnSetFilterBool)(f, c_clean.as_ptr(), guides != Guides::Noisy && has_alb);
            if let (Some(bits), Some(set_float)) = (input_scale, api.oidnSetFilterFloat) {
                // A fixed scale replaces OIDN's autoexposure (a region denoised with its full frame's value).
                set_float(f, c("inputScale").as_ptr(), f32::from_bits(bits));
            }
            set_quality(f);
            // The tiled autoexposure plan commits once the complete input
            // film is available. Its exposure can change between frames.
            if plan.tiles.is_none() || input_scale.is_some() {
                (api.oidnCommitFilter)(f);
            }
            Some(())
        })();
        if ok.is_none() || device_error(api, dev) {
            plan.release(api);
            return None;
        }
        Some(plan)
    }
}

unsafe fn device_error(api: &Api, dev: Handle) -> bool {
    let mut msg: *const c_char = std::ptr::null();
    if (api.oidnGetDeviceError)(dev, &mut msg) != 0 {
        if !msg.is_null() && neoblender_ir::envvar::var("OIDN_DEBUG").is_ok() {
            eprintln!("OIDN error: {}", CStr::from_ptr(msg).to_string_lossy());
        }
        return true;
    }
    false
}

fn quality_for(spp: u32) -> i32 {
    match neoblender_ir::envvar::var("OIDN_QUALITY")
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "fast" => 4,
        "balanced" => 5,
        "high" => 6,
        // Default: the "fast" network for preview budgets (measured on the four showcase scenes at
        // 24 spp: within +-0.2 dB PSNR of "high" against the Cycles reference, at half the cost),
        // OIDN's default "high" for final-quality sample counts.
        _ => {
            if spp <= 64 {
                4
            } else {
                0
            }
        }
    }
}

const MAX_PLANS: usize = 3;

/// Join on every return path, including a failed Metal render. This only
/// commits the exact output plan. No warmup image or dummy execution.
#[cfg(target_os = "macos")]
pub(crate) struct StillPlan(Option<std::thread::JoinHandle<()>>);

#[cfg(target_os = "macos")]
impl Drop for StillPlan {
    fn drop(&mut self) {
        if self.0.take().is_some_and(|t| t.join().is_err()) {
            eprintln!("nb: OIDN plan worker failed");
        }
    }
}

#[cfg(target_os = "macos")]
pub(crate) fn prepare_glass_plan(w: usize, h: usize) -> StillPlan {
    let job = std::thread::Builder::new()
        .name("oidn-still-plan".into())
        .spawn(move || {
            let start = std::time::Instant::now();
            let key: Key = (w, h, 6, Guides::BalancedPrefilter, true, true, None);
            if device().is_none() {
                return;
            }
            let Some(m) = gpu_device() else { return };
            let Ok(mut d) = m.lock() else { return };
            if d.plans.iter().any(|p| p.key == key) || d.plans.len() >= MAX_PLANS {
                return;
            }
            // Executing the exact shape forces lazy driver work into the
            // trace. Charge all of it to this frame. With edit=false run()
            // never retains guides, and all real inputs overwrite the scratch.
            if neoblender_ir::envvar::var("CAUSTICS_OVERLAP").as_deref() == Ok("2") {
                let zero = vec![[0.; 3]; w * h];
                // SAFETY: the shared mutex guards all access, each input
                // has exactly the shape specified in the filter key.
                if unsafe { run(&mut d, false, key, &zero, Some(&zero), Some(&zero), None) }.is_none() {
                    eprintln!("nb: failed parallel OIDN execution");
                } else {
                    eprintln!(
                        "hb: parallel oidn  {:.2} ms (execute)",
                        start.elapsed().as_secs_f64() * 1e3
                    );
                }
                return;
            }
            // SAFETY: the device mutex excludes other builders and executions,
            // and a successful plan remains owned by this same device.
            if let Some(plan) = unsafe { Plan::build(d.api, d.dev, key, d.kind) } {
                d.plans.push(plan);
                if neoblender_ir::envvar::var_os("DEBUG").is_some() {
                    eprintln!("hb: parallel oidn  {:.2} ms", start.elapsed().as_secs_f64() * 1e3);
                }
            }
        })
        .ok();
    StillPlan(job)
}

fn retain_guides(key: Key, edit: bool, metal_still: bool) -> bool {
    // At most one snapshot per device. Bound the pair of RGB32F inputs
    // to 24 MiB for edits, 48 MiB for explicitly requested Metal stills.
    key.3 == Guides::Prefilter
        && key.4
        && key.5
        && key.0.checked_mul(key.1).is_some_and(|px| {
            if edit {
                px <= 1_048_576
            } else {
                metal_still && key.2 == 6 && px <= 2_097_152
            }
        })
}

#[test]
fn exact_still_guide_limits() {
    let mut k: Key = (2048, 1024, 6, Guides::Prefilter, true, true, None);
    assert!(retain_guides(k, false, true));
    assert!(!retain_guides(k, false, false));
    assert!(!retain_guides(k, true, true));
    k.0 += 1;
    assert!(!retain_guides(k, false, true));
    k.0 = 1024;
    assert!(retain_guides(k, true, false));
    k.2 = 5;
    assert!(!retain_guides(k, false, true));
    k.2 = 6;
    k.3 = Guides::BalancedPrefilter;
    assert!(!retain_guides(k, false, true));
    k.3 = Guides::Prefilter;
    k.5 = false;
    assert!(!retain_guides(k, false, true));
}

// A stream of changing seeds would copy both large guide buffers on
// every miss. Don't even allocate a snapshot for a changed seed. After
// the stream settles the next frame can prime the cache again.
fn admit_still_seed(previous: &mut Option<u64>, seed: Option<u64>) -> bool {
    let Some(seed) = seed else { return false };
    previous.replace(seed).is_none_or(|old| old == seed)
}

#[test]
fn still_seed_switch_avoids_snapshots_until_input_settles() {
    let mut previous = None;
    assert!(!admit_still_seed(&mut previous, None));
    assert!(admit_still_seed(&mut previous, Some(5)));
    assert!(admit_still_seed(&mut previous, Some(5)));
    for seed in [4, 3, 2, 1, 0, 1 << 32, u64::MAX] {
        assert!(!admit_still_seed(&mut previous, Some(seed)));
    }
    assert!(admit_still_seed(&mut previous, Some(u64::MAX)));
}

/// Run `key` on device `d`, building (and caching) its plan if needed.
unsafe fn run(
    d: &mut Device,
    edit: bool,
    key: Key,
    color: &[[f32; 3]],
    albedo: Option<&[[f32; 3]]>,
    normal: Option<&[[f32; 3]]>,
    still_seed: Option<u64>,
) -> Option<Vec<[f32; 3]>> {
    let opt_in = !edit
        && d.kind == "metal"
        && still_seed.is_some()
        && neoblender_ir::envvar::var("STILL_EXACT_GUIDES").as_deref() == Ok("1");
    let mut retain = retain_guides(key, edit, opt_in);
    if opt_in && retain && !admit_still_seed(&mut d.still_seed, still_seed) {
        retain = false;
        if neoblender_ir::envvar::var_os("OIDN_DEBUG").is_some() {
            eprintln!("oidn[metal]: seed change, no guide snapshot");
        }
    }
    let execution = if retain { Execution::Retain } else { Execution::Fresh };
    let out = execute_plan(d, edit, key, color, albedo, normal, execution);
    if out.is_none() && d.kind == "metal" {
        eprintln!("nb: OIDN Metal GPU failed, output rejected");
    }
    out
}

fn verify_guides(key: Key, kind: &str, filters: usize, reuse: bool, retain: bool) -> Option<()> {
    if neoblender_ir::envvar::var("OIDN_VERIFY_GUIDES").as_deref() == Ok("1") {
        if !matches!(key, (_, _, 6, Guides::Prefilter, true, true, _))
            || kind != "metal"
            || filters != 3
            || reuse
            || retain
        {
            eprintln!("nb: invalid measured OIDN plan");
            return None;
        }
        eprintln!("nb: OIDN Metal high accurate cleanAux albedo normal fresh");
    }
    Some(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Execution {
    Warm,
    Fresh,
    Retain,
}

unsafe fn execute_plan(
    d: &mut Device,
    edit: bool,
    key: Key,
    color: &[[f32; 3]],
    albedo: Option<&[[f32; 3]]>,
    normal: Option<&[[f32; 3]]>,
    execution: Execution,
) -> Option<Vec<[f32; 3]>> {
    // Scope includes filter setup, transfers, both guide prefilters and colour.
    // Count one physical command window for the entire film, across all tiles.
    #[cfg(all(target_os = "macos", feature = "bench-oidn-commands"))]
    let _commands = (d.kind == "metal" && neoblender_ir::envvar::var("OIDN_VERIFY_GUIDES").as_deref() == Ok("1"))
        .then(commands::Window::begin);
    let api = d.api;
    let dev = d.dev;
    let dbg = neoblender_ir::envvar::var("OIDN_DEBUG").is_ok();
    let t0 = std::time::Instant::now();
    if let Some(i) = d.plans.iter().position(|p| p.key == key) {
        let p = d.plans.remove(i);
        d.plans.push(p);
    } else {
        if d.plans.len() >= MAX_PLANS {
            d.plans.remove(0).release(api);
        }
        d.plans.push(Plan::build(api, dev, key, d.kind)?);
        if dbg {
            eprintln!(
                "oidn[{}]: filter commit {:.1}ms",
                d.kind,
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
    }
    // Even with a matching plan, check both complete inputs every time.
    // The caller can change lighting, geometry, material or seed in place.
    let retain = execution == Execution::Retain;
    let inputs = albedo.zip(normal).filter(|_| retain);
    let (plan, other) = d.plans.split_last_mut()?;
    if inputs.is_some() {
        for p in other {
            p.guides = None;
        }
    }
    let tiled = plan.tiles.is_some();
    let reuse = inputs.is_some_and(|(a, n)| plan.guides.as_ref().is_some_and(|g| g.matches(a, n, tiled)));
    if dbg && retain {
        eprintln!("oidn[{}]: exact guide reuse={reuse}", d.kind);
    }
    verify_guides(key, d.kind, if reuse { 1 } else { plan.filters.len() }, reuse, retain)?;
    if !reuse {
        plan.guides = inputs.map(|(a, n)| GuideSnapshot {
            raw: GuideInputs {
                albedo: a.to_vec(),
                normal: n.to_vec(),
            },
            clean: None,
        });
    }
    if tiled {
        let out = tiles::execute(api, dev, plan, color, albedo?, normal?, execution == Execution::Warm);
        if out.is_none() {
            d.plans.pop()?.release(api);
        }
        return out;
    }
    let t = std::time::Instant::now();
    let write = |b: Handle, v: &[[f32; 3]]| {
        let (p, len) = as_bytes(v);
        (api.oidnWriteBuffer)(b, 0, len, p);
    };
    write(plan.color, color);
    if !reuse {
        if let (Some(b), Some(a)) = (plan.albedo, albedo) {
            write(b, a);
        }
        if let (Some(b), Some(nm)) = (plan.normal, normal) {
            write(b, nm);
        }
    }
    // Always execute the colour filter. A device error below evicts the
    // entire plan, including any newly cached guide inputs.
    let first = if reuse { plan.filters.len() - 1 } else { 0 };
    let filters = &plan.filters[first..];
    let queued = api.queued_filters.filter(|_| {
        !edit
            && d.kind == "metal"
            && key.2 == 6
            && filters.len() > 1
            && crate::renderer_core_enabled()
            && neoblender_ir::envvar::var("CORE_OIDN_BATCH").as_deref() == Ok("1")
    });
    let n = key.0 * key.1;
    let mut out = vec![[0.0f32; 3]; n];
    // SAFETY: prefilters and colour share one ordered OIDN device. The
    // plan owns every input/output buffer. No borrowed host memory is
    // queued, and the fence precedes readback, error checks and eviction.
    if let Some((enqueue, sync)) = queued {
        for &f in filters {
            enqueue(f);
        }
        sync(dev);
        if dbg {
            eprintln!("oidn[metal]: queued {} filters", filters.len());
        }
    } else {
        for &f in filters {
            (api.oidnExecuteFilter)(f);
        }
    }
    (api.oidnReadBuffer)(plan.output, 0, n * 12, out.as_mut_ptr() as *mut c_void);
    if dbg {
        eprintln!("oidn[{}]: execute {:.1}ms", d.kind, t.elapsed().as_secs_f64() * 1000.0);
    }
    if device_error(api, dev) {
        if let Some(p) = d.plans.pop() {
            p.release(api);
        }
        return None;
    }
    Some(out)
}

#[cfg(all(test, target_os = "macos"))]
#[test]
#[ignore = "requires an idle Metal GPU with OIDN"]
fn exact_still_metal_prefilters_match_fresh_filters_after_edits() {
    let mut dev = gpu_device().unwrap().lock().unwrap();
    let k: Key = (96, 64, 6, Guides::Prefilter, true, true, None);
    let mut color = vec![[0.4, 0.3, 0.2]; k.0 * k.1];
    let mut a = vec![[0.3, 0.6, 0.9]; color.len()];
    let mut n = vec![[0., 0., 1.]; color.len()];
    let mut last = None;
    for step in 0..6 {
        match step {
            1 => color.fill([1., 0.5, 0.25]),
            2 => a[17] = [1., 0., 0.],
            3 => a[17] = a[0],
            4 => n[17] = [0., 1., 0.],
            5 => n[17] = n[0],
            _ => (),
        }
        let matches = dev
            .plans
            .iter()
            .find(|p| p.key == k)
            .and_then(|p| p.guides.as_ref())
            .is_some_and(|inputs| inputs.matches(&a, &n, false));
        assert_eq!(matches, step == 1);
        let mut render = |retain| unsafe {
            let execution = if retain { Execution::Retain } else { Execution::Fresh };
            execute_plan(&mut dev, false, k, &color, Some(&a), Some(&n), execution).unwrap()
        };
        let got = render(true);
        assert_eq!(got, render(false));
        assert_eq!(got, render(true));
        if step == 1 {
            assert_ne!(last.as_ref(), Some(&got));
        }
        last = Some(got);
    }
}

/// Denoise `color` (linear HDR) with optional albedo/normal guides. Returns `None` if OIDN is missing
/// or reports an error, so callers can fall back.
pub fn denoise(
    w: usize,
    h: usize,
    color: &[[f32; 3]],
    albedo: Option<&[[f32; 3]]>,
    normal: Option<&[[f32; 3]]>,
    spp: u32,
) -> Option<Vec<[f32; 3]>> {
    denoise_on(w, h, color, albedo, normal, spp, true).map(|(v, _)| v)
}

/// [`denoise`], also returning the OIDN device that ran it ("cpu" / "metal"). `gpu_ok = false` keeps
/// this call on the primary device even when the GPU assist is enabled.
pub fn denoise_on(
    w: usize,
    h: usize,
    color: &[[f32; 3]],
    albedo: Option<&[[f32; 3]]>,
    normal: Option<&[[f32; 3]]>,
    spp: u32,
    gpu_ok: bool,
) -> Option<(Vec<[f32; 3]>, &'static str)> {
    denoise_on_profile(w, h, color, albedo, normal, spp, gpu_ok, false)
}

/// Prefilter both fresh camera guides before the high-quality colour pass.
#[cfg(feature = "huge-scenes")]
pub(crate) fn denoise_camera_film(
    w: usize,
    h: usize,
    color: &[[f32; 3]],
    albedo: &[[f32; 3]],
    normal: &[[f32; 3]],
) -> Option<(Vec<[f32; 3]>, &'static str)> {
    let n = w.checked_mul(h)?;
    if n == 0 || color.len() != n || albedo.len() != n || normal.len() != n {
        return None;
    }
    let mut d = device()?.lock().ok()?;
    let key = (w, h, 6, Guides::Prefilter, true, true, None);
    let rgb = unsafe { run(&mut d, false, key, color, Some(albedo), Some(normal), None) }?;
    Some((rgb, d.kind))
}

/// Select the high-quality clean-guide network for difficult specular stills, without changing process environment.
#[allow(clippy::too_many_arguments)]
pub fn denoise_on_profile(
    w: usize,
    h: usize,
    color: &[[f32; 3]],
    albedo: Option<&[[f32; 3]]>,
    normal: Option<&[[f32; 3]]>,
    spp: u32,
    gpu_ok: bool,
    quality: bool,
) -> Option<(Vec<[f32; 3]>, &'static str)> {
    use crate::pathtracer::OidnDevice;
    let policy = if gpu_ok {
        OidnDevice::Assist
    } else {
        OidnDevice::Primary
    };
    denoise_scaled(w, h, color, albedo, normal, spp, policy, quality, None, None)
}

/// [`denoise_on_profile`] with a fixed input scale (OIDN `inputScale`) instead of OIDN's autoexposure when
/// `input_scale` is set: a region of a frame must be denoised with the frame's scale (`crate::region`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_scaled(
    w: usize,
    h: usize,
    color: &[[f32; 3]],
    albedo: Option<&[[f32; 3]]>,
    normal: Option<&[[f32; 3]]>,
    spp: u32,
    policy: crate::pathtracer::OidnDevice,
    quality: bool,
    input_scale: Option<f32>,
    still_seed: Option<u64>,
) -> Option<(Vec<[f32; 3]>, &'static str)> {
    let n = w * h;
    if color.len() != n || n == 0 {
        return None;
    }
    let albedo = albedo.filter(|a| a.len() == n);
    let normal = if albedo.is_some() {
        normal.filter(|a| a.len() == n)
    } else {
        None
    };
    let accurate = quality
        || neoblender_ir::envvar::var("OIDN_PREFILTER")
            .map(|m| m.eq_ignore_ascii_case("accurate"))
            .unwrap_or(false);
    let key: Key = (
        w,
        h,
        if quality { 6 } else { quality_for(spp) },
        if accurate { Guides::Prefilter } else { Guides::Noisy },
        albedo.is_some(),
        normal.is_some(),
        input_scale.map(f32::to_bits),
    );
    let primary = device()?;

    use crate::pathtracer::OidnDevice;
    // Interactive sessions reuse a fixed-size image. Compile its quality
    // filter once, without changing the device of any other request.
    if matches!(
        policy,
        OidnDevice::Edit
            | OidnDevice::PreferMetal
            | OidnDevice::PreferMetalCleanGuides
            | OidnDevice::PreferMetalPlane
            | OidnDevice::PreferMetalBalancedGuides
            | OidnDevice::PreferMetalPacked
            | OidnDevice::PreferMetalAlbedo
    ) && neoblender_ir::envvar::var_os("OIDN_DEVICE").is_none()
    {
        if let Some(gd) = gpu_device() {
            if let Ok(mut g) = gd.lock() {
                let mut gpu_key = key;
                if quality && albedo.is_some() && normal.is_some() {
                    gpu_key.3 = match policy {
                        OidnDevice::PreferMetalCleanGuides | OidnDevice::PreferMetalPlane => Guides::Clean,
                        OidnDevice::PreferMetalBalancedGuides => Guides::BalancedPrefilter,
                        _ => key.3,
                    };
                }
                if quality && policy == OidnDevice::PreferMetalPacked {
                    if let Some(plan) =
                        full_joint(gpu_key, policy, neoblender_ir::envvar::var("CORE_NET").ok().as_deref())
                    {
                        let mut alb = albedo?.to_vec();
                        let mut nrm = normal?.to_vec();
                        still_band::joint(w, &mut alb, &mut nrm, 16.);
                        // Do not silently benchmark a second filter on failure.
                        return unsafe { run(&mut g, false, plan, color, Some(&alb), Some(&nrm), None) }
                            .map(|out| (out, "oidn-full-joint-metal"));
                    }
                }
                if quality
                    && matches!(
                        policy,
                        OidnDevice::PreferMetalPlane
                            | OidnDevice::PreferMetalBalancedGuides
                            | OidnDevice::PreferMetalPacked
                            | OidnDevice::PreferMetalAlbedo
                    )
                {
                    let step = neoblender_ir::envvar::var("CORE_ROI").ok().and_then(|s| s.parse().ok());
                    if let (Some(step), Some(a), Some(n)) = (step, albedo, normal) {
                        let separate = matches!(policy, OidnDevice::PreferMetalPacked)
                            && neoblender_ir::envvar::var("CORE_ISLANDS").as_deref() == Ok("1");
                        if let Some(band) = still_band::Layout::detect(w, h, step, color, a, n, separate) {
                            // Autoexposure must be measured on the original
                            // frame. Scale before packing so a changing exposure
                            // never forces recompilation of the network.
                            let scale = input_scale.unwrap_or_else(|| crate::denoiser::oidn_autoexposure(w, h, color));
                            if g.api.oidnSetFilterFloat.is_some() && scale.is_finite() && (1e-6..=1e6).contains(&scale)
                            {
                                let (region, backend) = packed_plan(
                                    gpu_key,
                                    band.packed_width(),
                                    policy,
                                    neoblender_ir::envvar::var("CORE_GLASS_AUX").ok().as_deref(),
                                    neoblender_ir::envvar::var("CORE_NET").ok().as_deref(),
                                );
                                if neoblender_ir::envvar::var_os("DEBUG").is_some() {
                                    eprintln!(
                                        "nb: oidn region {band:?} network {}x{h} prefilter albedo={} normal={}",
                                        region.0,
                                        region.3.prefilter(false),
                                        region.3.prefilter(true)
                                    );
                                }
                                let rgb = band.pack(color, scale);
                                let mut alb = band.pack(a, 1.);
                                let mut nrm = band.pack(n, 1.);
                                if region.3 == Guides::Joint {
                                    still_band::joint(region.0, &mut alb, &mut nrm, 16.);
                                }
                                if let Some(filtered) =
                                    unsafe { run(&mut g, false, region, &rgb, Some(&alb), Some(&nrm), None) }
                                {
                                    if region.3 == Guides::Joint
                                        && neoblender_ir::envvar::var("CORE_TANGENT").as_deref() == Ok("1")
                                    {
                                        if neoblender_ir::envvar::var_os("DEBUG").is_some() {
                                            eprintln!("nb: tangent resolve within native band");
                                        }
                                        return Some((band.expand_guided(&filtered, scale, Some((a, n))), backend));
                                    }
                                    return Some((band.expand_guided(&filtered, scale, None), backend));
                                }
                                eprintln!("nb: region denoise failed, retrying full image");
                            }
                        }
                    }
                }
                if let Some(out) = unsafe {
                    run(
                        &mut g,
                        policy == OidnDevice::Edit,
                        gpu_key,
                        color,
                        albedo,
                        normal,
                        still_seed,
                    )
                } {
                    return Some((out, "metal"));
                }
            }
        }
    } else if policy == OidnDevice::Assist
        && GPU_ASSIST.load(Ordering::Relaxed)
        && primary.lock().map(|d| d.kind == "cpu").unwrap_or(false)
    {
        if let Some(gd) = gpu_device() {
            // Busy = a background build is running: do not wait for it.
            if let Ok(mut g) = gd.try_lock() {
                if g.plans.iter().any(|p| p.key == key) {
                    if let Some(out) = unsafe { run(&mut g, false, key, color, albedo, normal, still_seed) } {
                        return Some((out, "metal"));
                    }
                } else {
                    drop(g);
                    spawn_gpu_build(key);
                }
            }
        }
    }
    let mut d = primary.lock().ok()?;
    let kind = d.kind;
    unsafe { run(&mut d, false, key, color, albedo, normal, still_seed) }.map(|v| (v, kind))
}
