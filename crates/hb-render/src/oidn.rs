//! Intel Open Image Denoise, loaded at run time (no link-time dependency).
//!
//! Blender ships OIDN 2.x (CPU + Metal devices) and so does the `bpy` wheel, so on any machine that can
//! run the `.blend` bridge the same denoiser Cycles uses is available. The library is `dlopen`ed from
//! `$HB_OIDN_LIB`, the bundled Blender.app, or the project's `.venv-bpy` wheel. When it cannot be found,
//! callers fall back to the built-in A-Trous filter.
//!
//! Prefilter: "Fast" by default (albedo/normal passed as-is, `cleanAux = false`). Cycles defaults to
//! "Accurate" (denoise the guides first); on the showcase scenes at 24 spp both give the same PSNR against a
//! 1024 spp Cycles reference while Fast is ~6x cheaper (180 ms vs 1.2 s at 640x480 on CPU), so it is the
//! default. `HB_OIDN_PREFILTER=accurate` restores Cycles' behaviour. Network: "fast" for <= 64 spp
//! (~85 ms, same PSNR as "high" on the showcase scenes), OIDN's "high" above; `HB_OIDN_QUALITY=fast|balanced|high`
//! overrides, `HB_OIDN_DEVICE=metal` tries the GPU device (slow to initialise per process).

use std::ffi::{c_char, c_void, CStr, CString};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

extern "C" {
    fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

const RTLD_NOW: i32 = 0x2;
const RTLD_LOCAL: i32 = 0x4;
const OIDN_FORMAT_FLOAT3: i32 = 3;
const OIDN_DEVICE_TYPE_DEFAULT: i32 = 0;
const OIDN_DEVICE_TYPE_CPU: i32 = 1;
const OIDN_DEVICE_TYPE_METAL: i32 = 5;

type Handle = *mut c_void;

#[allow(non_snake_case)]
struct Api {
    oidnNewDevice: unsafe extern "C" fn(i32) -> Handle,
    oidnCommitDevice: unsafe extern "C" fn(Handle),
    oidnGetDeviceError: unsafe extern "C" fn(Handle, *mut *const c_char) -> i32,
    oidnNewBuffer: unsafe extern "C" fn(Handle, usize) -> Handle,
    oidnWriteBuffer: unsafe extern "C" fn(Handle, usize, usize, *const c_void),
    oidnReadBuffer: unsafe extern "C" fn(Handle, usize, usize, *mut c_void),
    oidnReleaseBuffer: unsafe extern "C" fn(Handle),
    oidnNewFilter: unsafe extern "C" fn(Handle, *const c_char) -> Handle,
    oidnSetFilterImage: unsafe extern "C" fn(Handle, *const c_char, Handle, i32, usize, usize, usize, usize, usize),
    oidnSetFilterBool: unsafe extern "C" fn(Handle, *const c_char, bool),
    oidnSetFilterInt: unsafe extern "C" fn(Handle, *const c_char, i32),
    oidnCommitFilter: unsafe extern "C" fn(Handle),
    oidnExecuteFilter: unsafe extern "C" fn(Handle),
    oidnReleaseFilter: unsafe extern "C" fn(Handle),
}

unsafe impl Send for Api {}
unsafe impl Sync for Api {}

struct Device {
    api: &'static Api,
    dev: Handle,
    kind: &'static str,
}
unsafe impl Send for Device {}

fn candidate_libs() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Ok(p) = std::env::var("HB_OIDN_LIB") {
        v.push(PathBuf::from(p));
    }
    v.push(PathBuf::from("/Applications/Blender.app/Contents/Resources/lib/libOpenImageDenoise.dylib"));
    if let Ok(exe) = std::env::current_exe() {
        // target/release/hb -> project root
        for anc in exe.ancestors().skip(1).take(4) {
            let venv = anc.join(".venv-bpy/lib");
            if let Ok(rd) = std::fs::read_dir(&venv) {
                for e in rd.flatten() {
                    v.push(e.path().join("site-packages/bpy/lib/libOpenImageDenoise.dylib"));
                }
            }
        }
    }
    v.push(PathBuf::from("/usr/local/lib/libOpenImageDenoise.dylib"));
    v.push(PathBuf::from("/opt/homebrew/lib/libOpenImageDenoise.dylib"));
    v
}

fn load_api() -> Option<Api> {
    if std::env::var("HB_OIDN").map(|v| v == "0" || v.eq_ignore_ascii_case("off")).unwrap_or(false) {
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
                unsafe { std::mem::transmute::<*mut c_void, _>(p) }
            }};
        }
        return Some(Api {
            oidnNewDevice: sym!(oidnNewDevice),
            oidnCommitDevice: sym!(oidnCommitDevice),
            oidnGetDeviceError: sym!(oidnGetDeviceError),
            oidnNewBuffer: sym!(oidnNewBuffer),
            oidnWriteBuffer: sym!(oidnWriteBuffer),
            oidnReadBuffer: sym!(oidnReadBuffer),
            oidnReleaseBuffer: sym!(oidnReleaseBuffer),
            oidnNewFilter: sym!(oidnNewFilter),
            oidnSetFilterImage: sym!(oidnSetFilterImage),
            oidnSetFilterBool: sym!(oidnSetFilterBool),
            oidnSetFilterInt: sym!(oidnSetFilterInt),
            oidnCommitFilter: sym!(oidnCommitFilter),
            oidnExecuteFilter: sym!(oidnExecuteFilter),
            oidnReleaseFilter: sym!(oidnReleaseFilter),
        });
    }
    None
}

fn api() -> Option<&'static Api> {
    static API: OnceLock<Option<Api>> = OnceLock::new();
    API.get_or_init(load_api).as_ref()
}

fn device() -> Option<&'static Mutex<Device>> {
    static DEV: OnceLock<Option<Mutex<Device>>> = OnceLock::new();
    DEV.get_or_init(|| {
        let api = api()?;
        let pref = std::env::var("HB_OIDN_DEVICE").unwrap_or_default().to_ascii_lowercase();
        let order: Vec<(i32, &'static str)> = match pref.as_str() {
            "cpu" => vec![(OIDN_DEVICE_TYPE_CPU, "cpu")],
            "metal" | "gpu" => vec![(OIDN_DEVICE_TYPE_METAL, "metal"), (OIDN_DEVICE_TYPE_CPU, "cpu")],
            "default" => vec![(OIDN_DEVICE_TYPE_DEFAULT, "default")],
            _ => vec![(OIDN_DEVICE_TYPE_CPU, "cpu"), (OIDN_DEVICE_TYPE_DEFAULT, "default")],
        };
        for (ty, kind) in order {
            let dev = unsafe { (api.oidnNewDevice)(ty) };
            if dev.is_null() {
                continue;
            }
            unsafe { (api.oidnCommitDevice)(dev) };
            let mut msg: *const c_char = std::ptr::null();
            let err = unsafe { (api.oidnGetDeviceError)(dev, &mut msg) };
            if err != 0 {
                continue;
            }
            return Some(Mutex::new(Device { api, dev, kind }));
        }
        None
    })
    .as_ref()
}

/// Which OIDN device is in use (`None` when OIDN is unavailable).
pub fn device_kind() -> Option<&'static str> {
    device().map(|d| d.lock().map(|g| g.kind).unwrap_or("?"))
}

fn as_bytes(v: &[[f32; 3]]) -> (*const c_void, usize) {
    (v.as_ptr() as *const c_void, std::mem::size_of_val(v))
}

/// Denoise `color` (linear HDR) with optional albedo/normal guides. Returns `None` if OIDN is missing
/// or reports an error, so callers can fall back.
pub fn denoise(w: usize, h: usize, color: &[[f32; 3]], albedo: Option<&[[f32; 3]]>, normal: Option<&[[f32; 3]]>, spp: u32) -> Option<Vec<[f32; 3]>> {
    let n = w * h;
    if color.len() != n || n == 0 {
        return None;
    }
    let dbg = std::env::var("HB_OIDN_DEBUG").is_ok();
    let t0 = std::time::Instant::now();
    let dev_lock = device()?;
    if dbg {
        eprintln!("oidn: device ready in {:.1}ms", t0.elapsed().as_secs_f64() * 1000.0);
    }
    let d = dev_lock.lock().ok()?;
    let api = d.api;
    let dev = d.dev;
    let bytes = n * 12;
    let c_color = CString::new("color").unwrap();
    let c_albedo = CString::new("albedo").unwrap();
    let c_normal = CString::new("normal").unwrap();
    let c_output = CString::new("output").unwrap();
    let c_hdr = CString::new("hdr").unwrap();
    let c_clean = CString::new("cleanAux").unwrap();
    let c_rt = CString::new("RT").unwrap();

    unsafe {
        let mut bufs: Vec<Handle> = Vec::new();
        let mut filters: Vec<Handle> = Vec::new();
        let new_buf = |data: Option<&[[f32; 3]]>, bufs: &mut Vec<Handle>| -> Handle {
            let b = (api.oidnNewBuffer)(dev, bytes);
            if !b.is_null() {
                if let Some(d) = data {
                    let (p, len) = as_bytes(d);
                    (api.oidnWriteBuffer)(b, 0, len, p);
                }
                bufs.push(b);
            }
            b
        };
        let b_color = new_buf(Some(color), &mut bufs);
        let b_out = new_buf(None, &mut bufs);
        let b_alb = albedo.filter(|a| a.len() == n).map(|a| new_buf(Some(a), &mut bufs));
        let b_nrm = if b_alb.is_some() { normal.filter(|a| a.len() == n).map(|a| new_buf(Some(a), &mut bufs)) } else { None };

        let mode = std::env::var("HB_OIDN_PREFILTER").unwrap_or_default().to_ascii_lowercase();
        let accurate = mode == "accurate";
        let quality: i32 = match std::env::var("HB_OIDN_QUALITY").unwrap_or_default().to_ascii_lowercase().as_str() {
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
        };
        let c_quality = CString::new("quality").unwrap();
        // Prefilter the auxiliary images ("Accurate" mode)
        let prefilter = |name: &CString, buf: Handle, filters: &mut Vec<Handle>| {
            let t = std::time::Instant::now();
            let f = (api.oidnNewFilter)(dev, c_rt.as_ptr());
            if f.is_null() {
                return;
            }
            (api.oidnSetFilterImage)(f, name.as_ptr(), buf, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            (api.oidnSetFilterImage)(f, c_output.as_ptr(), buf, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            if quality != 0 {
                (api.oidnSetFilterInt)(f, c_quality.as_ptr(), quality);
            }
            (api.oidnCommitFilter)(f);
            let tc = t.elapsed().as_secs_f64() * 1000.0;
            (api.oidnExecuteFilter)(f);
            if dbg {
                eprintln!("oidn: prefilter {:?} commit {:.1}ms total {:.1}ms", name, tc, t.elapsed().as_secs_f64() * 1000.0);
            }
            filters.push(f);
        };
        if accurate {
            if let Some(b) = b_alb {
                prefilter(&c_albedo, b, &mut filters);
            }
            if let Some(b) = b_nrm {
                prefilter(&c_normal, b, &mut filters);
            }
        }

        let f = (api.oidnNewFilter)(dev, c_rt.as_ptr());
        let mut ok = !f.is_null() && !b_color.is_null() && !b_out.is_null();
        if ok {
            filters.push(f);
            (api.oidnSetFilterImage)(f, c_color.as_ptr(), b_color, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            if let Some(b) = b_alb {
                (api.oidnSetFilterImage)(f, c_albedo.as_ptr(), b, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            }
            if let Some(b) = b_nrm {
                (api.oidnSetFilterImage)(f, c_normal.as_ptr(), b, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            }
            (api.oidnSetFilterImage)(f, c_output.as_ptr(), b_out, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            (api.oidnSetFilterBool)(f, c_hdr.as_ptr(), true);
            (api.oidnSetFilterBool)(f, c_clean.as_ptr(), accurate && b_alb.is_some());
            if quality != 0 {
                (api.oidnSetFilterInt)(f, c_quality.as_ptr(), quality);
            }
            let t = std::time::Instant::now();
            (api.oidnCommitFilter)(f);
            let tc = t.elapsed().as_secs_f64() * 1000.0;
            (api.oidnExecuteFilter)(f);
            if dbg {
                eprintln!("oidn: main commit {:.1}ms total {:.1}ms", tc, t.elapsed().as_secs_f64() * 1000.0);
            }
        }
        let mut msg: *const c_char = std::ptr::null();
        if (api.oidnGetDeviceError)(dev, &mut msg) != 0 {
            if !msg.is_null() && std::env::var("HB_OIDN_DEBUG").is_ok() {
                eprintln!("OIDN error: {}", CStr::from_ptr(msg).to_string_lossy());
            }
            ok = false;
        }
        let mut out = vec![[0.0f32; 3]; n];
        if ok {
            (api.oidnReadBuffer)(b_out, 0, bytes, out.as_mut_ptr() as *mut c_void);
        }
        for f in filters {
            (api.oidnReleaseFilter)(f);
        }
        for b in bufs {
            (api.oidnReleaseBuffer)(b);
        }
        if ok {
            Some(out)
        } else {
            None
        }
    }
}
