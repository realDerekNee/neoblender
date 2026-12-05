//! `--features portable-math`: route the C math library calls of this binary to the pure-Rust `libm`
//! crate, which is the implementation Rust's std uses on `wasm32-unknown-unknown`.
//!
//! Why: transcendental functions are not correctly rounded, and Apple's libsystem_m, glibc and musl/libm
//! disagree in the last ulp for some inputs. That is enough to change a few `.glb` normal floats, a
//! `powf`-converted colour and a handful of preview pixels by one LSB. With this feature the native `hb`
//! produces byte-identical output to the WASM build (and to other platforms built the same way).
//! It is off by default so the default native output stays exactly what it was.
//!
//! How: Rust lowers `f64::sin` etc. to calls of the C symbols `sin`, `cos`, ...; defining those symbols in
//! the executable makes the static linker bind the binary's own references to them instead of the system
//! library (shared libraries loaded later, e.g. OIDN, keep the system libm). LLVM also rewrites some calls
//! into platform-specific ones (`sin`+`cos` -> `__sincos_stret` / `sincos`, `pow(10, x)` -> `__exp10` /
//! `exp10`), so those are mapped back to what the wasm build computes. Check with
//! `nm -u target/release/neoblender` that no math symbol is left undefined after adding new math calls.

#![allow(clippy::missing_safety_doc)]

macro_rules! unary {
    ($($name:ident: $t:ty),* $(,)?) => {
        $(
            #[no_mangle]
            pub extern "C" fn $name(x: $t) -> $t {
                libm::$name(x)
            }
        )*
    };
}

macro_rules! binary {
    ($($name:ident: $t:ty),* $(,)?) => {
        $(
            #[no_mangle]
            pub extern "C" fn $name(x: $t, y: $t) -> $t {
                libm::$name(x, y)
            }
        )*
    };
}

unary!(
    sin: f64, cos: f64, tan: f64, asin: f64, acos: f64, atan: f64,
    sinh: f64, cosh: f64, tanh: f64, asinh: f64, acosh: f64, atanh: f64,
    exp: f64, exp2: f64, expm1: f64, log: f64, log2: f64, log10: f64, log1p: f64, cbrt: f64,
    sinf: f32, cosf: f32, tanf: f32, asinf: f32, acosf: f32, atanf: f32,
    sinhf: f32, coshf: f32, tanhf: f32, asinhf: f32, acoshf: f32, atanhf: f32,
    expf: f32, exp2f: f32, expm1f: f32, logf: f32, log2f: f32, log10f: f32, log1pf: f32, cbrtf: f32,
);

binary!(pow: f64, atan2: f64, hypot: f64, powf: f32, atan2f: f32, hypotf: f32);

// LLVM turns `pow(10, x)` into exp10 only where the platform libm has it; wasm keeps `pow`.
#[cfg(target_os = "macos")]
#[no_mangle]
pub extern "C" fn __exp10(x: f64) -> f64 {
    libm::pow(10.0, x)
}

#[cfg(target_os = "macos")]
#[no_mangle]
pub extern "C" fn __exp10f(x: f32) -> f32 {
    libm::powf(10.0, x)
}

#[cfg(target_os = "linux")]
#[no_mangle]
pub extern "C" fn exp10(x: f64) -> f64 {
    libm::pow(10.0, x)
}

#[cfg(target_os = "linux")]
#[no_mangle]
pub extern "C" fn exp10f(x: f32) -> f32 {
    libm::powf(10.0, x)
}

// LLVM merges `sin(x)` + `cos(x)` into one call; wasm computes them separately.
#[cfg(target_os = "macos")]
#[repr(C)]
pub struct SinCos {
    s: f64,
    c: f64,
}

#[cfg(target_os = "macos")]
#[repr(C)]
pub struct SinCosF {
    s: f32,
    c: f32,
}

#[cfg(target_os = "macos")]
#[no_mangle]
pub extern "C" fn __sincos_stret(x: f64) -> SinCos {
    SinCos {
        s: libm::sin(x),
        c: libm::cos(x),
    }
}

#[cfg(target_os = "macos")]
#[no_mangle]
pub extern "C" fn __sincosf_stret(x: f32) -> SinCosF {
    SinCosF {
        s: libm::sinf(x),
        c: libm::cosf(x),
    }
}

#[cfg(target_os = "linux")]
#[no_mangle]
pub unsafe extern "C" fn sincos(x: f64, s: *mut f64, c: *mut f64) {
    *s = libm::sin(x);
    *c = libm::cos(x);
}

#[cfg(target_os = "linux")]
#[no_mangle]
pub unsafe extern "C" fn sincosf(x: f32, s: *mut f32, c: *mut f32) {
    *s = libm::sinf(x);
    *c = libm::cosf(x);
}
