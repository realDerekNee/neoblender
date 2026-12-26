//! Metal denoiser: Intel Open Image Denoise's RT UNet with OIDN's own trained weights
//! (`rt_hdr_alb_nrm_small`, the network OIDN runs at `quality = fast`), as hand-written Metal compute
//! kernels on the tracer's device and queue (`metal_nn.metal`). No MPSGraph and no per-size compilation:
//! the kernels take the image size as a runtime parameter, so the pipelines are built once per process and
//! any size runs immediately; a new size only allocates its activation buffers.
//!
//! Pre/post-processing follows OIDN 2.5 exactly (`core/unet_filter.cpp`, `devices/gpu/gpu_input_process.h`,
//! `gpu_output_process.h`, `gpu_autoexposure.h`): autoexposure (log-average luminance of <= 16x16 bins,
//! key 0.18), HDR input scaled by it and mapped through the PU transfer function normalised to PU(65504),
//! albedo clamped to [0, 1], normal mapped to [0, 1], the image zero-padded to a multiple of 16, and the
//! inverse transform on the way out. Activations are fp16, accumulation fp32.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Mutex, OnceLock};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::*;

const SRC: &str = include_str!("metal_nn.metal");
/// Apache-2.0, from github.com/RenderKit/oidn-weights (see weights/README.md).
const WEIGHTS: &[u8] = include_bytes!("../weights/rt_hdr_alb_nrm_small.tza");
/// Default output pixels per threadgroup along a row, and SIMD groups per threadgroup.
const DEFAULT_TM: usize = 32;
const DEFAULT_NSG: usize = 2;

fn nn_tm() -> usize {
    neoblender_ir::envvar::var("NN_TM")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&v| v == 16 || v == 32 || v == 64 || v == 128)
        .unwrap_or(DEFAULT_TM)
}
fn nn_nsg() -> usize {
    neoblender_ir::envvar::var("NN_NSG")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&v| v == 1 || v == 2 || v == 4 || v == 8)
        .unwrap_or(DEFAULT_NSG)
}

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Pso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type Dev = ProtocolObject<dyn MTLDevice>;
type Queue = ProtocolObject<dyn MTLCommandQueue>;
type CmdBuf = ProtocolObject<dyn MTLCommandBuffer>;

// ---------------------------------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------------------------------

struct Tensor {
    dims: Vec<usize>,
    data: Vec<f32>,
}

/// OIDN tensor archive v2 (`core/tza.cpp`).
fn parse_tza(b: &[u8]) -> Result<BTreeMap<String, Tensor>, String> {
    let bad = || "invalid weights blob".to_string();
    let rd = |p: usize, n: usize| b.get(p..p + n).ok_or_else(bad);
    let u16_at = |p: usize| rd(p, 2).map(|s| u16::from_le_bytes([s[0], s[1]]) as usize);
    let u32_at = |p: usize| rd(p, 4).map(|s| u32::from_le_bytes(s.try_into().unwrap()) as usize);
    let u64_at = |p: usize| rd(p, 8).map(|s| u64::from_le_bytes(s.try_into().unwrap()) as usize);
    if u16_at(0)? != 0x41D7 || rd(2, 1)?[0] != 2 {
        return Err(bad());
    }
    let mut p = u64_at(4)?;
    let n = u32_at(p)?;
    p += 4;
    let mut out = BTreeMap::new();
    for _ in 0..n {
        let nl = u16_at(p)?;
        let name = String::from_utf8(rd(p + 2, nl)?.to_vec()).map_err(|_| bad())?;
        p += 2 + nl;
        let nd = rd(p, 1)?[0] as usize;
        p += 1;
        let dims: Vec<usize> = (0..nd).map(|i| u32_at(p + 4 * i)).collect::<Result<_, _>>()?;
        p += 4 * nd + nd; // dims + layout string
        let ty = rd(p, 1)?[0];
        let off = u64_at(p + 1)?;
        p += 9;
        let count: usize = dims.iter().product();
        let data = match ty {
            b'h' => rd(off, 2 * count)?
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            b'f' => rd(off, 4 * count)?
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            _ => return Err(bad()),
        };
        out.insert(name, Tensor { dims, data });
    }
    Ok(out)
}

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            // subnormal: m * 2^-24
            return f32::from_bits(s) + (if s != 0 { -1.0 } else { 1.0 }) * (m as f32) * (1.0 / 16_777_216.0);
        }
    } else if e == 31 {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

/// f32 -> IEEE half, round to nearest even.
fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32;
    let m = b & 0x7f_ffff;
    if e == 255 {
        return s | 0x7c00 | if m != 0 { 0x200 } else { 0 };
    }
    let e16 = e - 112;
    if e16 >= 31 {
        return s | 0x7c00;
    }
    if e16 <= 0 {
        if e16 < -10 {
            return s;
        }
        let m = m | 0x80_0000;
        let shift = (14 - e16) as u32;
        let half = 1u32 << (shift - 1);
        let r = m & ((1 << shift) - 1);
        let mut v = m >> shift;
        if r > half || (r == half && v & 1 == 1) {
            v += 1;
        }
        return s | v as u16;
    }
    let mut v = ((e16 as u32) << 10) | (m >> 13);
    let r = m & 0x1fff;
    if r > 0x1000 || (r == 0x1000 && v & 1 == 1) {
        v += 1; // may carry into the exponent (correct rounding up to inf)
    }
    s | v as u16
}

#[derive(Default)]
struct Pack {
    half: Vec<u16>,
    bias: Vec<f32>,
}

impl Pack {
    fn align(&mut self) {
        while self.half.len() % 64 != 0 {
            self.half.push(0);
        }
    }

    /// Input channels [ci0, ci0 + n) of an OIHW 3x3 weight as [ky][kx][cin_pad][cout_pad].
    fn conv(&mut self, w: &Tensor, ci0: usize, n: usize, cin_pad: usize, cout_pad: usize) -> usize {
        self.align();
        let (o, i) = (w.dims[0], w.dims[1]);
        let off = self.half.len();
        for ky in 0..3 {
            for kx in 0..3 {
                for ci in 0..cin_pad {
                    for co in 0..cout_pad {
                        let v = if ci < n && co < o {
                            w.data[((co * i + ci0 + ci) * 3 + ky) * 3 + kx]
                        } else {
                            0.0
                        };
                        self.half.push(f32_to_f16(v));
                    }
                }
            }
        }
        off
    }

    /// Input channels [0, c0) (the upsampled source) as per-output-phase 2x2 weights [t][s][r][c][c0][cout]:
    /// a 3x3 conv on a nearest-upsampled tensor touches only 2x2 low-res pixels per output phase, so taps
    /// that land on the same low-res pixel are summed (in f32, rounded once).
    fn up(&mut self, w: &Tensor, c0: usize, cout: usize) -> usize {
        self.align();
        let i = w.dims[1];
        // rows(t, r): output parity t, low-res tap r -> kernel rows
        let taps = |t: usize, r: usize| -> &'static [usize] {
            match (t, r) {
                (0, 0) => &[0],
                (0, _) => &[1, 2],
                (_, 0) => &[0, 1],
                _ => &[2],
            }
        };
        let off = self.half.len();
        for t in 0..2 {
            for s in 0..2 {
                for r in 0..2 {
                    for c in 0..2 {
                        for ci in 0..c0 {
                            for co in 0..cout {
                                let mut v = 0.0f32;
                                for &ky in taps(t, r) {
                                    for &kx in taps(s, c) {
                                        v += w.data[((co * i + ci) * 3 + ky) * 3 + kx];
                                    }
                                }
                                self.half.push(f32_to_f16(v));
                            }
                        }
                    }
                }
            }
        }
        off
    }

    fn bias(&mut self, b: &Tensor, pad: usize) -> usize {
        while self.bias.len() % 16 != 0 {
            self.bias.push(0.0);
        }
        let off = self.bias.len();
        self.bias
            .extend((0..pad).map(|c| b.data.get(c).copied().unwrap_or(0.0)));
        off
    }
}

// ---------------------------------------------------------------------------------------------------
// Network
// ---------------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Kind {
    Conv,
    Pool,
    Up,
    Out,
}

/// One UNet layer: kernel, weight offsets (halves), bias offset (floats).
#[derive(Clone, Copy)]
struct Layer {
    kind: Kind,
    pso: usize,
    w0: usize,
    w1: usize,
    b: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct InParams {
    w: i32,
    h: i32,
    nw: i32,
    nh: i32,
    stride: i32,
    inv: f32,
    norm_scale: f32,
    rcp_norm: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ConvParams {
    w: i32,
    h: i32,
    img_w: i32,
    img_h: i32,
}

/// PU(65504) as OIDN computes it (`TransferFunction` constructor, f32 math).
fn pu_max() -> f32 {
    let y = 65504.0f32;
    1.926_532_5e-1_f32 * (y + 6.260_261e-3_f32).ln() + 9.986_201_5e-1_f32
}

struct Net {
    dev: &'static Dev,
    queue: &'static Queue,
    /// ae_bins, ae_reduce, input_process, then the conv kernels referenced by `Layer::pso`
    psos: Vec<Pso>,
    layers: Vec<Layer>,
    wbuf: Buffer,
    bbuf: Buffer,
    plans: Mutex<Vec<Plan>>,
    // Animation plans never share writable buffers with still/CPU denoise.
    anim_plans: Mutex<Vec<Plan>>,
    tm: usize,
    nsg: usize,
    init_ms: f64,
}

unsafe impl Send for Net {}
unsafe impl Sync for Net {}

const CONV_KERNELS: [&str; 9] = [
    "conv_16_32",
    "conv_32_32",
    "conv_64_64",
    "conv_64_32",
    "conv_pool_32_32",
    "upconv_32_32_64",
    "upconv_64_32_64",
    "upconv_32_16_32",
    "conv_out_32",
];

fn buf_with<T: Copy>(dev: &Dev, data: &[T]) -> Result<Buffer, String> {
    let len = std::mem::size_of_val(data).max(16);
    let p = NonNull::new(data.as_ptr() as *mut c_void).ok_or("null")?;
    unsafe { dev.newBufferWithBytes_length_options(p, len, MTLResourceOptions::StorageModeShared) }
        .ok_or_else(|| "buffer alloc".into())
}

fn init() -> Result<Net, String> {
    let t0 = std::time::Instant::now();
    let (dev, queue) = crate::metal_pt::device_queue()?;
    let tz = parse_tza(WEIGHTS)?;
    let get = |n: &str| tz.get(n).ok_or_else(|| format!("weights: missing {n}"));

    let tm = nn_tm();
    let nsg = nn_nsg();
    let opts = MTLCompileOptions::new();
    opts.setLanguageVersion(MTLLanguageVersion::Version4_0);
    if neoblender_ir::envvar::var_os("METAL_SAFE_MATH").is_none() {
        opts.setMathMode(MTLMathMode::Fast);
    }
    // HB_NN_SALT changes the source text, defeating the OS shader cache (to measure a cold compile).
    let salt = neoblender_ir::envvar::var("NN_SALT").unwrap_or_default();
    let src = format!("// {salt}\n#define NN_TM {tm}\n#define NN_NSG {nsg}\n{SRC}");
    let lib = dev
        .newLibraryWithSource_options_error(&NSString::from_str(&src), Some(&opts))
        .map_err(|e| format!("Metal NN compile failed: {}", e.localizedDescription()))?;
    let t_compile = t0.elapsed().as_secs_f64() * 1e3;
    let mut psos = Vec::new();
    for name in ["ae_bins", "ae_reduce", "input_process"]
        .iter()
        .chain(CONV_KERNELS.iter())
        .chain(["smooth_glints"].iter())
    {
        let f = lib
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or_else(|| format!("kernel {name} missing"))?;
        let pso = dev
            .newComputePipelineStateWithFunction_error(&f)
            .map_err(|e| format!("Metal NN pipeline {name}: {}", e.localizedDescription()))?;
        psos.push(pso);
    }
    let kidx = |n: &str| 3 + CONV_KERNELS.iter().position(|k| *k == n).unwrap();

    // Weights: OIDN's layer names, our kernels.
    let mut pk = Pack::default();
    let mut layers = Vec::new();
    let mut conv = |pk: &mut Pack,
                    name: &str,
                    kind: Kind,
                    kernel: &str,
                    cin_pad: usize,
                    cout_pad: usize,
                    up: Option<(usize, usize)>|
     -> Result<(), String> {
        let w = get(&format!("{name}.weight"))?;
        let b = get(&format!("{name}.bias"))?;
        let (w0, w1) = match up {
            Some((c0, c1_pad)) => {
                let c1 = w.dims[1] - c0;
                (pk.up(w, c0, cout_pad), pk.conv(w, c0, c1, c1_pad, cout_pad))
            }
            None => (pk.conv(w, 0, w.dims[1], cin_pad, cout_pad), 0),
        };
        layers.push(Layer {
            kind,
            pso: kidx(kernel),
            w0,
            w1,
            b: pk.bias(b, cout_pad),
        });
        Ok(())
    };
    // Channel counts are those of rt_*_small; a mismatch is caught by the dims check below.
    let expect = [
        ("enc_conv0", 32, 9),
        ("enc_conv1", 32, 32),
        ("enc_conv2", 32, 32),
        ("enc_conv3", 32, 32),
        ("enc_conv4", 32, 32),
        ("enc_conv5a", 32, 32),
        ("enc_conv5b", 32, 32),
        ("dec_conv4a", 64, 64),
        ("dec_conv4b", 64, 64),
        ("dec_conv3a", 64, 96),
        ("dec_conv3b", 64, 64),
        ("dec_conv2a", 64, 96),
        ("dec_conv2b", 32, 64),
        ("dec_conv1a", 32, 41),
        ("dec_conv1b", 32, 32),
        ("dec_conv0", 3, 32),
    ];
    for (n, o, i) in expect {
        let w = get(&format!("{n}.weight"))?;
        if w.dims != [o, i, 3, 3] {
            return Err(format!("weights: {n} has shape {:?}", w.dims));
        }
    }
    conv(&mut pk, "enc_conv0", Kind::Conv, "conv_16_32", 16, 32, None)?;
    for n in ["enc_conv1", "enc_conv2", "enc_conv3", "enc_conv4"] {
        conv(&mut pk, n, Kind::Pool, "conv_pool_32_32", 32, 32, None)?;
    }
    conv(&mut pk, "enc_conv5a", Kind::Conv, "conv_32_32", 32, 32, None)?;
    conv(&mut pk, "enc_conv5b", Kind::Conv, "conv_32_32", 32, 32, None)?;
    conv(
        &mut pk,
        "dec_conv4a",
        Kind::Up,
        "upconv_32_32_64",
        0,
        64,
        Some((32, 32)),
    )?;
    conv(&mut pk, "dec_conv4b", Kind::Conv, "conv_64_64", 64, 64, None)?;
    conv(
        &mut pk,
        "dec_conv3a",
        Kind::Up,
        "upconv_64_32_64",
        0,
        64,
        Some((64, 32)),
    )?;
    conv(&mut pk, "dec_conv3b", Kind::Conv, "conv_64_64", 64, 64, None)?;
    conv(
        &mut pk,
        "dec_conv2a",
        Kind::Up,
        "upconv_64_32_64",
        0,
        64,
        Some((64, 32)),
    )?;
    conv(&mut pk, "dec_conv2b", Kind::Conv, "conv_64_32", 64, 32, None)?;
    conv(
        &mut pk,
        "dec_conv1a",
        Kind::Up,
        "upconv_32_16_32",
        0,
        32,
        Some((32, 16)),
    )?;
    conv(&mut pk, "dec_conv1b", Kind::Conv, "conv_32_32", 32, 32, None)?;
    conv(&mut pk, "dec_conv0", Kind::Out, "conv_out_32", 32, 16, None)?;
    let wbuf = buf_with(dev, &pk.half)?;
    let bbuf = buf_with(dev, &pk.bias)?;
    let init_ms = t0.elapsed().as_secs_f64() * 1e3;
    if neoblender_ir::envvar::var_os("DEBUG").is_some() {
        eprintln!(
            "hb: metal-nn init {init_ms:7.2} ms (shader compile {t_compile:.2} ms, {} pipelines)",
            psos.len()
        );
    }
    Ok(Net {
        dev,
        queue,
        psos,
        layers,
        wbuf,
        bbuf,
        plans: Mutex::new(Vec::new()),
        anim_plans: Mutex::new(Vec::new()),
        tm,
        nsg,
        init_ms,
    })
}

fn net() -> Result<&'static Net, String> {
    static N: OnceLock<Result<Net, String>> = OnceLock::new();
    N.get_or_init(init).as_ref().map_err(|e| e.clone())
}

// ---------------------------------------------------------------------------------------------------
// Per-size buffers
// ---------------------------------------------------------------------------------------------------

/// Activation buffers for one image size (fp16, zero border, see the shader), plus I/O staging.
struct Plan {
    w: usize,
    h: usize,
    /// level sizes (network size = image size rounded up to 16, then halved per level)
    lv: [(usize, usize); 5],
    inp: Buffer,
    l0: [Buffer; 2],
    pools: [Buffer; 4],
    e5: [Buffer; 2],
    d4: [Buffer; 2],
    d3: [Buffer; 2],
    d2: [Buffer; 2],
    bins: Buffer,
    /// autoexposure input scale (`[0]`); shared, so a fixed scale can be written and the measured one read back
    scale: Buffer,
    /// f32 RGB output (image size)
    out: Buffer,
    /// Video only. Read adjacent network predictions without aliasing the destination.
    glints: Option<Buffer>,
    /// f32 RGB staging for CPU-side inputs (color, albedo, normal), allocated on first use
    staging: Option<[Buffer; 3]>,
    /// activation buffers still need their one-time zero fill
    fresh: bool,
    /// device memory held by this plan
    bytes: usize,
}

unsafe impl Send for Plan {}

fn act_bytes(lv: (usize, usize), c: usize, tm: usize) -> usize {
    ((lv.0 + 2) * (lv.1 + 2) + 2 * tm + 8) * c * 2
}

impl Plan {
    fn new(dev: &Dev, w: usize, h: usize, tm: usize) -> Result<Plan, String> {
        let nw = w.div_ceil(16) * 16;
        let nh = h.div_ceil(16) * 16;
        let lv = [0, 1, 2, 3, 4].map(|l| (nw >> l, nh >> l));
        let private = |bytes: usize| {
            dev.newBufferWithLength_options(bytes, MTLResourceOptions::StorageModePrivate)
                .ok_or_else(|| "buffer alloc".to_string())
        };
        let shared = |bytes: usize| {
            dev.newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
                .ok_or_else(|| "buffer alloc".to_string())
        };
        let act = |l: usize, c: usize| private(act_bytes(lv[l], c, tm));
        let nbins = h.div_ceil(16) * w.div_ceil(16);
        Ok(Plan {
            w,
            h,
            lv,
            inp: act(0, 16)?,
            l0: [act(0, 32)?, act(0, 32)?],
            pools: [act(1, 32)?, act(2, 32)?, act(3, 32)?, act(4, 32)?],
            e5: [act(4, 32)?, act(4, 32)?],
            d4: [act(3, 64)?, act(3, 64)?],
            d3: [act(2, 64)?, act(2, 64)?],
            d2: [act(1, 64)?, act(1, 32)?],
            bins: private(nbins * 4)?,
            scale: shared(16)?,
            out: shared(w * h * 12)?,
            staging: None,
            glints: None,
            fresh: true,
            bytes: (act_bytes(lv[0], 80, tm)
                + act_bytes(lv[1], 128, tm)
                + act_bytes(lv[2], 160, tm)
                + act_bytes(lv[3], 160, tm)
                + act_bytes(lv[4], 96, tm))
                + w * h * 48,
        })
    }

    fn activations(&self) -> Vec<&Buffer> {
        let mut v = vec![&self.inp];
        for a in [&self.l0, &self.e5, &self.d4, &self.d3, &self.d2] {
            v.extend(a.iter());
        }
        v.extend(self.pools.iter());
        v
    }
}

/// Where the denoiser reads its inputs: f32 buffers with `stride` floats per pixel, scaled by `inv`.
pub(crate) struct Inputs<'a> {
    pub color: &'a ProtocolObject<dyn MTLBuffer>,
    pub albedo: &'a ProtocolObject<dyn MTLBuffer>,
    pub normal: &'a ProtocolObject<dyn MTLBuffer>,
    pub stride: i32,
    pub inv: f32,
    /// Fixed input scale instead of the autoexposure measured on these pixels (a region of a frame is denoised
    /// with the frame's value, `crate::region`).
    pub scale: Option<f32>,
    /// Enable the video-only pass for raw float4 sums with a luminance second moment.
    pub smooth_glints: bool,
}

struct Enc<'a> {
    enc: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    net: &'a Net,
    /// `HB_NN_PROFILE`: every dispatch in its own command buffer, timed separately
    profile: Option<std::cell::RefCell<Vec<(usize, Retained<CmdBuf>)>>>,
}

impl Enc<'_> {
    fn run(
        &self,
        pso: usize,
        bufs: &[(&ProtocolObject<dyn MTLBuffer>, usize, usize)],
        bytes: &[(&[u8], usize)],
        groups: (usize, usize, usize),
        threads: (usize, usize),
    ) {
        let own = self.profile.as_ref().map(|_| {
            let cb = self.net.queue.commandBuffer().expect("command buffer");
            let e = cb.computeCommandEncoder().expect("encoder");
            (cb, e)
        });
        let e = own.as_ref().map(|o| &o.1).unwrap_or(&self.enc);
        e.setComputePipelineState(&self.net.psos[pso]);
        unsafe {
            for &(b, off, i) in bufs {
                e.setBuffer_offset_atIndex(Some(b), off, i);
            }
            for &(d, i) in bytes {
                e.setBytes_length_atIndex(NonNull::new(d.as_ptr() as *mut c_void).unwrap(), d.len(), i);
            }
        }
        e.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: groups.0,
                height: groups.1,
                depth: groups.2,
            },
            MTLSize {
                width: threads.0,
                height: threads.1,
                depth: 1,
            },
        );
        if let (Some((cb, e)), Some(p)) = (own, &self.profile) {
            e.endEncoding();
            cb.commit();
            p.borrow_mut().push((pso, cb));
        }
    }

    fn filter_glints(
        &self,
        prediction: &Buffer,
        sums: &ProtocolObject<dyn MTLBuffer>,
        normals: &ProtocolObject<dyn MTLBuffer>,
        output: &Buffer,
        ip: &InParams,
    ) {
        self.run(
            3 + CONV_KERNELS.len(),
            &[(prediction, 0, 0), (sums, 0, 1), (normals, 0, 2), (output, 0, 3)],
            &[(as_bytes(ip), 4)],
            ((ip.w as usize).div_ceil(8), (ip.h as usize).div_ceil(8), 1),
            (8, 8),
        );
    }

    fn finish(self) {
        self.enc.endEncoding();
        if let Some(p) = self.profile {
            let v = p.into_inner();
            let mut tot = 0.0;
            for (pso, cb) in &v {
                cb.waitUntilCompleted();
                let ms = (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3;
                tot += ms;
                let name = ["ae_bins", "ae_reduce", "input_process"]
                    .iter()
                    .chain(CONV_KERNELS.iter())
                    .chain(["smooth_glints"].iter())
                    .nth(*pso)
                    .unwrap();
                eprintln!("  {name:<18} {ms:7.3} ms");
            }
            eprintln!("  {:<18} {tot:7.3} ms", "sum");
        }
    }
}

fn as_bytes<T: Copy>(v: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v as *const T as *const u8, std::mem::size_of::<T>()) }
}

// Keep one physical buffer for ordinary renders. In paced mode the
// U-Net is split only between layers. All stages see the same exposure,
// skip connections, padded borders and activation buffers. Encode every
// stage before committing anything, so a failed encoder cannot leave an
// in-flight writer to a plan that the caller is about to release.
struct FilterCommands(Vec<Retained<CmdBuf>>);

impl FilterCommands {
    fn new(queue: &Queue) -> Result<Self, String> {
        let paced = neoblender_ir::envvar::var("CORE_PACED").as_deref() == Ok("1")
            && neoblender_ir::envvar::var_os("NN_PROFILE").is_none();
        Self::allocate(queue, paced)
    }

    fn allocate(queue: &Queue, paced: bool) -> Result<Self, String> {
        let stages = if paced { 7 } else { 1 };
        let mut buffers = Vec::with_capacity(stages);
        for stage in 0..stages {
            let cb = queue.commandBuffer().ok_or("NN command buffer")?;
            if paced {
                cb.setLabel(Some(&NSString::from_str(&format!("nb.nn.{stage}"))));
            }
            buffers.push(cb);
        }
        Ok(Self(buffers))
    }

    fn first(&self) -> &CmdBuf {
        &self.0[0]
    }

    fn last(&self) -> &CmdBuf {
        self.0.last().unwrap()
    }

    fn commit(&self) {
        for cb in &self.0 {
            cb.commit();
        }
    }

    fn completed(&self) -> bool {
        self.last().waitUntilCompleted();
        self.0.iter().all(|cb| cb.status() == MTLCommandBufferStatus::Completed)
    }

    // Preserve the existing end-to-end GPU span, including any gap between
    // layers. Never accept a failed intermediate buffer even if post finished.
    fn interval(&self, previous_end: f64) -> Result<(f64, f64), String> {
        self.last().waitUntilCompleted();
        for cb in &self.0 {
            check(cb)?;
        }
        let begin = self.first().GPUStartTime().max(previous_end);
        Ok((begin, self.last().GPUEndTime().max(begin)))
    }
}

impl Net {
    /// Encode the whole denoiser into `cb`; the result lands in `plan.out` (f32 RGB, image size).
    fn encode(&self, commands: &FilterCommands, plan: &mut Plan, inp: &Inputs) -> Result<(), String> {
        let cb = commands.first();
        if inp.smooth_glints && plan.glints.is_none() {
            debug_assert!(inp.stride == 4 && inp.inv > 0.);
            let bytes = plan.w * plan.h * 12;
            plan.glints = Some(
                self.dev
                    .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModePrivate)
                    .ok_or("glint buffer alloc")?,
            );
            plan.bytes += bytes;
        }
        if plan.fresh {
            let blit = cb.blitCommandEncoder().ok_or("blit encoder")?;
            for b in plan.activations() {
                blit.fillBuffer_range_value(
                    b,
                    NSRange {
                        location: 0,
                        length: b.length(),
                    },
                    0,
                );
            }
            blit.endEncoding();
            // Only a successfully completed command establishes zero borders.
        }
        let profile = neoblender_ir::envvar::var_os("NN_PROFILE").map(|_| std::cell::RefCell::new(Vec::new()));
        let mut enc = Enc {
            enc: cb.computeCommandEncoder().ok_or("compute encoder")?,
            net: self,
            profile,
        };
        let (w, h) = (plan.w, plan.h);
        let (nw, nh) = plan.lv[0];
        let xmax = pu_max();
        let ip = InParams {
            w: w as i32,
            h: h as i32,
            nw: nw as i32,
            nh: nh as i32,
            stride: inp.stride,
            inv: inp.inv,
            norm_scale: (1.0f64 / xmax as f64) as f32,
            rcp_norm: xmax,
        };
        let (nbw, nbh) = (w.div_ceil(16), h.div_ceil(16));
        let ipb = as_bytes(&ip);
        if let Some(s) = inp.scale {
            // The caller holds the plan lock and no earlier command buffer still reads this plan.
            unsafe { (plan.scale.contents().as_ptr() as *mut f32).write(s) };
        } else {
            enc.run(
                0,
                &[(inp.color, 0, 0), (&plan.bins, 0, 1), (inp.albedo, 0, 3)],
                &[(ipb, 2)],
                (nbw, nbh, 1),
                (16, 16),
            );
            let nbins = (nbw * nbh) as i32;
            enc.run(
                1,
                &[(&plan.bins, 0, 0), (&plan.scale, 0, 1)],
                &[(as_bytes(&nbins), 2)],
                (1, 1, 1),
                (1024, 1),
            );
        }
        enc.run(
            2,
            &[
                (inp.color, 0, 0),
                (inp.albedo, 0, 1),
                (inp.normal, 0, 2),
                (&plan.scale, 0, 3),
                (&plan.inp, 0, 4),
            ],
            &[(ipb, 5)],
            (nw.div_ceil(8), nh.div_ceil(8), 1),
            (8, 8),
        );

        let boundary = |enc: &mut Enc<'_>, stage: usize| -> Result<(), String> {
            if commands.0.len() > 1 {
                enc.enc.endEncoding();
                enc.enc = commands.0[stage].computeCommandEncoder().ok_or("NN stage encoder")?;
            }
            Ok(())
        };
        let (wb, bb) = (&*self.wbuf, &*self.bbuf);
        let tm = self.tm;
        let tg = 32 * self.nsg;
        let mut li = self.layers.iter();
        let mut conv = |enc: &Enc<'_>, src: &Buffer, src1: Option<&Buffer>, dst: &Buffer, level: usize| {
            let l = *li.next().unwrap();
            let (lw, lh) = plan.lv[level];
            let cp = ConvParams {
                w: lw as i32,
                h: lh as i32,
                img_w: w as i32,
                img_h: h as i32,
            };
            let cpb = as_bytes(&cp);
            let w0 = l.w0 * 2;
            let b0 = l.b * 4;
            match l.kind {
                Kind::Conv | Kind::Pool => enc.run(
                    l.pso,
                    &[(src, 0, 0), (wb, w0, 1), (bb, b0, 2), (dst, 0, 3)],
                    &[(cpb, 4)],
                    (lw.div_ceil(tm), lh, 1),
                    (tg, 1),
                ),
                Kind::Up => enc.run(
                    l.pso,
                    &[
                        (src, 0, 0),
                        (src1.unwrap(), 0, 1),
                        (wb, w0, 2),
                        (wb, l.w1 * 2, 3),
                        (bb, b0, 4),
                        (dst, 0, 5),
                    ],
                    &[(cpb, 6)],
                    ((lw / 2).div_ceil(tm), lh, 2),
                    (tg, 1),
                ),
                Kind::Out => enc.run(
                    l.pso,
                    &[(src, 0, 0), (wb, w0, 1), (bb, b0, 2), (dst, 0, 3), (&plan.scale, 0, 5)],
                    &[(cpb, 4), (ipb, 6)],
                    (w.div_ceil(tm), h, 1),
                    (tg, 1),
                ),
            }
        };
        let p = &plan.pools;
        boundary(&mut enc, 1)?;
        conv(&enc, &plan.inp, None, &plan.l0[0], 0); // enc_conv0
        conv(&enc, &plan.l0[0], None, &p[0], 1); // enc_conv1 + pool
        conv(&enc, &p[0], None, &p[1], 2);
        boundary(&mut enc, 2)?;
        conv(&enc, &p[1], None, &p[2], 3);
        conv(&enc, &p[2], None, &p[3], 4);
        conv(&enc, &p[3], None, &plan.e5[0], 4); // enc_conv5a
        conv(&enc, &plan.e5[0], None, &plan.e5[1], 4);
        conv(&enc, &plan.e5[1], Some(&p[2]), &plan.d4[0], 3); // dec_conv4a
        conv(&enc, &plan.d4[0], None, &plan.d4[1], 3);
        boundary(&mut enc, 3)?;
        conv(&enc, &plan.d4[1], Some(&p[1]), &plan.d3[0], 2);
        conv(&enc, &plan.d3[0], None, &plan.d3[1], 2);
        conv(&enc, &plan.d3[1], Some(&p[0]), &plan.d2[0], 1);
        conv(&enc, &plan.d2[0], None, &plan.d2[1], 1);
        boundary(&mut enc, 4)?;
        conv(&enc, &plan.d2[1], Some(&plan.inp), &plan.l0[0], 0); // dec_conv1a
        boundary(&mut enc, 5)?;
        conv(&enc, &plan.l0[0], None, &plan.l0[1], 0);
        let glints = plan.glints.as_ref().filter(|_| inp.smooth_glints);
        boundary(&mut enc, 6)?;
        conv(&enc, &plan.l0[1], None, glints.unwrap_or(&plan.out), 0); // dec_conv0 + output transform
        if let Some(prediction) = glints {
            enc.filter_glints(prediction, inp.color, inp.normal, &plan.out, &ip);
        }
        enc.finish();
        Ok(())
    }
}

/// Plans for the most recent sizes (most recently used last), bounded by count and by memory.
const MAX_PLANS: usize = 3;
const MAX_PLAN_BYTES: usize = 1 << 30;
use crate::pathtracer::NN_MAX_PIXELS as MAX_PIXELS;

/// Report a denoiser failure once per process (callers fall back to OIDN).
pub(crate) fn warn_once(e: &str) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| eprintln!("hb: Metal denoiser unavailable ({e}); using OIDN"));
}

type Plans = std::sync::MutexGuard<'static, Vec<Plan>>;

/// Lock the plan cache with the plan for `w x h` last (built if needed). The lock is held until the
/// denoised image has been read back, so concurrent callers never share activation buffers.
fn lock_plan(net: &'static Net, w: usize, h: usize) -> Result<Plans, String> {
    let mut plans = net.plans.lock().map_err(|_| "plan lock")?;
    if let Some(i) = plans.iter().position(|p| p.w == w && p.h == h) {
        let p = plans.remove(i);
        plans.push(p);
    } else {
        if w * h > MAX_PIXELS {
            return Err(format!("{w}x{h} exceeds the single-pass limit"));
        }
        let p = Plan::new(net.dev, w, h, net.tm)?;
        while !plans.is_empty()
            && (plans.len() >= MAX_PLANS || plans.iter().map(|q| q.bytes).sum::<usize>() + p.bytes > MAX_PLAN_BYTES)
        {
            plans.remove(0);
        }
        plans.push(p);
    }
    Ok(plans)
}

/// Build the pipelines now (e.g. on a background thread at start-up); returns the time it took.
pub(crate) fn prewarm() -> Result<f64, String> {
    net().map(|n| n.init_ms)
}

fn check(cb: &CmdBuf) -> Result<f64, String> {
    cb.waitUntilCompleted();
    if cb.status() == MTLCommandBufferStatus::Error {
        return Err(format!(
            "Metal NN failed: {}",
            cb.error()
                .map(|e| e.localizedDescription().to_string())
                .unwrap_or_default()
        ));
    }
    Ok((cb.GPUEndTime() - cb.GPUStartTime()) * 1e3)
}

fn read_rgb(b: &ProtocolObject<dyn MTLBuffer>, n: usize) -> Vec<[f32; 3]> {
    unsafe { std::slice::from_raw_parts(b.contents().as_ptr() as *const [f32; 3], n) }.to_vec()
}

/// Denoise CPU-side buffers (linear HDR color, albedo, normal; `w * h` each). Returns the image and the
/// GPU time of the denoise command buffer (ms).
pub(crate) fn denoise(
    w: usize,
    h: usize,
    color: &[[f32; 3]],
    albedo: &[[f32; 3]],
    normal: &[[f32; 3]],
) -> Result<(Vec<[f32; 3]>, f64), String> {
    denoise_scaled(w, h, color, albedo, normal, None).map(|(v, ms, _)| (v, ms))
}

/// [`denoise`] with an optional fixed input scale; also returns the input scale used (measured or given).
pub(crate) fn denoise_scaled(
    w: usize,
    h: usize,
    color: &[[f32; 3]],
    albedo: &[[f32; 3]],
    normal: &[[f32; 3]],
    scale: Option<f32>,
) -> Result<(Vec<[f32; 3]>, f64, f32), String> {
    let n = w * h;
    if n == 0 || color.len() != n || albedo.len() != n || normal.len() != n {
        return Err("bad input size".into());
    }
    let net = net()?;
    let mut plans = lock_plan(net, w, h)?;
    let plan = plans.last_mut().unwrap();
    if plan.staging.is_none() {
        let b = || {
            net.dev
                .newBufferWithLength_options(n * 12, MTLResourceOptions::StorageModeShared)
                .ok_or("buffer alloc")
        };
        plan.staging = Some([b()?, b()?, b()?]);
    }
    let io = plan.staging.clone().unwrap();
    for (b, src) in io.iter().zip([color, albedo, normal]) {
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, b.contents().as_ptr() as *mut u8, n * 12) };
    }
    let cb = FilterCommands::new(net.queue)?;
    let inputs = Inputs {
        color: &io[0],
        albedo: &io[1],
        normal: &io[2],
        stride: 3,
        inv: 1.0,
        scale,
        smooth_glints: false,
    };
    net.encode(&cb, plan, &inputs)?;
    cb.commit();
    let result = cb.interval(0.).map(|(begin, end)| (end - begin) * 1e3);
    plan.fresh = result.is_err();
    let gpu_ms = result?;
    Ok((read_rgb(&plan.out, n), gpu_ms, read_scale(plan)))
}

fn read_scale(plan: &Plan) -> f32 {
    unsafe { (plan.scale.contents().as_ptr() as *const f32).read() }
}

/// Encode the denoiser behind the work already committed to the shared queue (the tracer's), reading the
/// tracer's accumulation buffers directly (no CPU round trip). `Pending::wait` returns the image.
pub(crate) fn submit(w: usize, h: usize, inputs: &Inputs) -> Result<Pending, String> {
    let net = net()?;
    let mut plans = lock_plan(net, w, h)?;
    let cb = FilterCommands::new(net.queue)?;
    net.encode(&cb, plans.last_mut().unwrap(), inputs)?;
    cb.commit();
    Ok(Pending { plans, cb, n: w * h })
}

pub(crate) struct Pending {
    plans: Plans,
    cb: FilterCommands,
    n: usize,
}

impl Drop for Pending {
    fn drop(&mut self) {
        // An error in a preceding operation can drop the plan before
        // wait_profiled. Never give another caller an in-flight plan.
        self.plans.last_mut().unwrap().fresh = !self.cb.completed();
    }
}

impl Pending {
    /// Wait for the GPU; returns the denoised image, the denoiser's GPU time (ms), the CPU readback time (ms)
    /// and the input scale it used. `prev_gpu_end` is the GPU end time of the work queued before it: its command
    /// buffer may be scheduled early, so its own start timestamp can precede the end of that work. CPU readback
    /// excludes the wait for GPU work.
    pub(crate) fn wait_profiled(self, prev_gpu_end: f64) -> Result<(Vec<[f32; 3]>, f64, f64, f32), String> {
        let (begin, end) = self.cb.interval(prev_gpu_end)?;
        let gpu_ms = (end - begin) * 1e3;
        let t = std::time::Instant::now();
        let plan = self.plans.last().unwrap();
        let rgb = read_rgb(&plan.out, self.n);
        Ok((rgb, gpu_ms, t.elapsed().as_secs_f64() * 1e3, read_scale(plan)))
    }
}

/// Check before allocating the animation plan or issuing any trace work.
pub(crate) fn check_animation_size(w: usize, h: usize) -> Result<(), String> {
    if w.saturating_mul(h) > MAX_PIXELS {
        return Err(format!(
            "animation denoiser image exceeds limit: {w}x{h}, maximum {MAX_PIXELS} pixels"
        ));
    }
    Ok(())
}

/// Separate queue submission for an animation frame whose accumulation
/// buffers are owned by the caller until this work completes. Wait explicitly
/// for the producer's event; there is no CPU-side fence or shared activation.
pub(crate) fn submit_animation(
    w: usize,
    h: usize,
    inputs: &Inputs,
    dependency: Option<(&ProtocolObject<dyn MTLEvent>, u64)>,
) -> Result<AnimPending, String> {
    check_animation_size(w, h)?;
    let net = net()?;
    // Detailed per-dispatch diagnostics intentionally use the original queue.
    if neoblender_ir::envvar::var_os("NN_PROFILE").is_some() {
        return Err("animation overlap disabled during NN_PROFILE".into());
    }
    let queue = crate::metal_pt::animation_queue(dependency.is_some())?;
    let mut plan = {
        let mut cache = net.anim_plans.lock().map_err(|_| "animation plan lock")?;
        if let Some(i) = cache.iter().position(|p| p.w == w && p.h == h) {
            cache.swap_remove(i)
        } else {
            drop(cache);
            Plan::new(net.dev, w, h, net.tm)?
        }
    };
    let cb = FilterCommands::new(queue)?;
    if let Some((event, value)) = dependency {
        cb.first().encodeWaitForEvent_value(event, value);
    }
    net.encode(&cb, &mut plan, inputs)?;
    cb.commit();
    Ok(AnimPending {
        net,
        plan: Some(plan),
        cb,
        n: w * h,
        separate_queue: dependency.is_some(),
    })
}

/// Submit animation denoiser and immediately append GPU postprocessing onto the SAME command buffer,
/// eliminating CPU readback of float3 color/albedo/normal/depth buffers.
pub(crate) fn submit_animation_post<F>(
    w: usize,
    h: usize,
    inputs: &Inputs,
    dependency: Option<(&ProtocolObject<dyn MTLEvent>, u64)>,
    encode_post: F,
) -> Result<AnimPending, String>
where
    F: FnOnce(&CmdBuf, &Buffer) -> Result<(), String>,
{
    check_animation_size(w, h)?;
    let net = net()?;
    if neoblender_ir::envvar::var_os("NN_PROFILE").is_some() {
        return Err("animation overlap disabled during NN_PROFILE".into());
    }
    let queue = crate::metal_pt::animation_queue(dependency.is_some())?;
    let mut plan = {
        let mut cache = net.anim_plans.lock().map_err(|_| "animation plan lock")?;
        if let Some(i) = cache.iter().position(|p| p.w == w && p.h == h) {
            cache.swap_remove(i)
        } else {
            drop(cache);
            Plan::new(net.dev, w, h, net.tm)?
        }
    };
    let cb = FilterCommands::new(queue)?;
    if let Some((event, value)) = dependency {
        cb.first().encodeWaitForEvent_value(event, value);
    }
    net.encode(&cb, &mut plan, inputs)?;
    encode_post(cb.last(), &plan.out)?;
    cb.commit();
    Ok(AnimPending {
        net,
        plan: Some(plan),
        cb,
        n: w * h,
        separate_queue: dependency.is_some(),
    })
}

/// Owns a denoiser plan until its GPU use and CPU readback are over, so the
/// producer can queue another frame without blocking on the still-image cache.
pub(crate) struct AnimPending {
    pub(crate) separate_queue: bool,
    net: &'static Net,
    plan: Option<Plan>,
    cb: FilterCommands,
    n: usize,
}

// Metal command buffers and plans are thread-safe resources; a single pending
// owner performs the wait and readback, and returns buffers only afterward.
unsafe impl Send for AnimPending {}

impl AnimPending {
    pub(crate) fn wait_profiled(self, trace_end: f64) -> Result<(Vec<[f32; 3]>, f64, f64, (f64, f64)), String> {
        let (begin, end) = self.cb.interval(trace_end)?;
        let t = std::time::Instant::now();
        let rgb = read_rgb(&self.plan.as_ref().unwrap().out, self.n);
        Ok((rgb, (end - begin) * 1e3, t.elapsed().as_secs_f64() * 1e3, (begin, end)))
    }

    pub(crate) fn wait_done(self, trace_end: f64) -> Result<(f64, (f64, f64)), String> {
        let (begin, end) = self.cb.interval(trace_end)?;
        Ok(((end - begin) * 1e3, (begin, end)))
    }
}

impl Drop for AnimPending {
    fn drop(&mut self) {
        if let Some(mut plan) = self.plan.take() {
            // Also safe on cancellation/early channel close.
            if !self.cb.completed() {
                return;
            }
            plan.fresh = false;
            if let Ok(mut cache) = self.net.anim_plans.lock() {
                while !cache.is_empty()
                    && (cache.len() >= 2 || cache.iter().map(|p| p.bytes).sum::<usize>() + plan.bytes > MAX_PLAN_BYTES)
                {
                    cache.remove(0);
                }
                cache.push(plan);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn animation_limit_applies_to_pixels_not_either_axis() {
        assert!(check_animation_size(4320, 1080).is_ok());
        assert!(check_animation_size(2160, 2160).is_ok());
        assert!(check_animation_size(2160, 2161).is_err());
        assert!(check_animation_size(usize::MAX, 2).is_err());
    }

    #[test]
    fn half_roundtrip() {
        for &x in &[0.0f32, 1.0, -2.5, 65504.0, 1e-5, 6.1e-5, 3.0e-8, 0.333_333_34, 1e9] {
            let h = f32_to_f16(x);
            let y = f16_to_f32(h);
            assert!(
                (x - y).abs() <= x.abs() * 1e-3 + 6e-8 || (x > 65504.0 && y.is_infinite()),
                "{x} -> {y}"
            );
            assert_eq!(f32_to_f16(y), h);
        }
    }

    /// Synthetic noisy image at an odd size: finite, deterministic, and much closer to the clean image.
    #[test]
    fn denoises_synthetic_image() {
        if crate::metal_pt::device_name().is_none() {
            return;
        }
        let (w, h) = (101, 67);
        let mut seed = 1u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as f32 / u32::MAX as f32
        };
        let clean: Vec<[f32; 3]> = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32 / w as f32, (i / w) as f32 / h as f32);
                [0.2 + x, 0.3 + 0.5 * y, 0.6 - 0.3 * x * y]
            })
            .collect();
        let noisy: Vec<[f32; 3]> = clean
            .iter()
            .map(|c| {
                let k = 0.4 + 1.2 * rnd();
                [c[0] * k, c[1] * k, c[2] * k]
            })
            .collect();
        let albedo = vec![[0.5f32; 3]; w * h];
        let normal = vec![[0.0f32, 0.0, 1.0]; w * h];
        let (a, _) = denoise(w, h, &noisy, &albedo, &normal).unwrap();
        let (b, _) = denoise(w, h, &noisy, &albedo, &normal).unwrap();
        assert!(a == b, "not deterministic");
        let mse = |v: &[[f32; 3]]| {
            v.iter()
                .zip(&clean)
                .map(|(p, q)| (0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f32>())
                .sum::<f32>()
                / (3 * w * h) as f32
        };
        assert!(a.iter().all(|p| p.iter().all(|v| v.is_finite())));
        eprintln!("metal-nn synthetic: mse {:.3e} (noisy {:.3e})", mse(&a), mse(&noisy));
        assert!(
            mse(&a) < 0.2 * mse(&noisy),
            "denoised mse {} vs noisy {}",
            mse(&a),
            mse(&noisy)
        );
    }

    #[test]
    fn thin_reflections_need_direction_and_noisy_paths() {
        if crate::metal_pt::device_name().is_none() {
            return;
        }
        let net = net().unwrap();
        let (w, h) = (85, 47);
        let mut prediction = vec![[0.1f32; 3]; w * h];
        let mut sums = vec![[6.4f32, 6.4, 6.4, 0.64]; w * h];
        let mut normals = vec![[0.0f32, 0., 64., 64.]; w * h];
        // Identical dotted vertical predictions. Only the first has rare
        // path contributions. Simulate a depth break on its right side.
        for y in 0..h {
            normals[y * w + 1][3] *= 2.;
            prediction[y * w + 2] = [0.15, 0.12, 0.4];
            if y % 4 == 0 {
                for x in [0, 40] {
                    let i = y * w + x;
                    prediction[i] = [0.4; 3];
                    sums[i] = [64., 64., 64., if x == 0 { 3500. } else { 64. }];
                }
            }
        }
        // A single bright observation is not evidence of a line.
        let point = 17 * w + 63;
        prediction[point] = [0.5; 3];
        sums[point] = [64., 64., 64., 3500.];
        let input = buf_with(net.dev, &prediction).unwrap();
        let sums = buf_with(net.dev, &sums).unwrap();
        let normals = buf_with(net.dev, &normals).unwrap();
        let output = buf_with(net.dev, &vec![[0f32; 3]; w * h]).unwrap();
        let cb = net.queue.commandBuffer().unwrap();
        let enc = Enc {
            enc: cb.computeCommandEncoder().unwrap(),
            net,
            profile: None,
        };
        let ip = InParams {
            w: w as i32,
            h: h as i32,
            nw: 0,
            nh: 0,
            stride: 4,
            inv: 1. / 64.,
            norm_scale: 1.,
            rcp_norm: 1.,
        };
        enc.filter_glints(&input, &sums, &normals, &output, &ip);
        enc.finish();
        cb.commit();
        check(&cb).unwrap();
        let filtered = read_rgb(&output, w * h);
        for y in 0..h {
            let i = y * w;
            assert!((0.115..0.27).contains(&filtered[i][0]), "row {y}: {:?}", filtered[i]);
            assert_eq!(filtered[i + 1..i + w], prediction[i + 1..i + w]);
        }
    }

    #[test]
    fn separate_animation_queue_waits_for_producer_event() {
        if crate::metal_pt::device_name().is_none() {
            return;
        }
        let (dev, queue) = crate::metal_pt::device_queue().unwrap();
        let (w, h) = (64, 48);
        let n = w * h;
        let color: Vec<[f32; 3]> = (0..n).map(|i| [0.2 + (i % w) as f32 / w as f32, 0.3, 0.6]).collect();
        let albedo = vec![[0.5f32; 3]; n];
        let normal = vec![[0.0f32, 0.0, 1.0]; n];
        let expected = denoise(w, h, &color, &albedo, &normal).unwrap().0;
        let staging = [
            buf_with(dev, &color).unwrap(),
            buf_with(dev, &albedo).unwrap(),
            buf_with(dev, &normal).unwrap(),
        ];
        let zero = vec![[0.0f32; 3]; n];
        let dst = std::array::from_fn::<_, 3, _>(|_| buf_with(dev, &zero).unwrap());
        let event = dev.newEvent().unwrap();
        let input = Inputs {
            color: &dst[0],
            albedo: &dst[1],
            normal: &dst[2],
            stride: 3,
            inv: 1.0,
            scale: None,
            smooth_glints: false,
        };
        // Split the same network at layer boundaries. The final image must
        // be bit-identical even when each stage owns a different encoder.
        let net = net().unwrap();
        let staged = FilterCommands::allocate(queue, true).unwrap();
        let mut plan = Plan::new(dev, w, h, net.tm).unwrap();
        let staged_input = Inputs {
            color: &staging[0],
            albedo: &staging[1],
            normal: &staging[2],
            stride: 3,
            inv: 1.,
            scale: None,
            smooth_glints: false,
        };
        net.encode(&staged, &mut plan, &staged_input).unwrap();
        staged.commit();
        staged.interval(0.).unwrap();
        assert_eq!(read_rgb(&plan.out, n), expected);
        // Submit the consumer before the producer. Only the event can
        // protect the first stage from reading uninitialized buffers.
        let pending = submit_animation(w, h, &input, Some((&*event, 1))).unwrap();
        let cb = queue.commandBuffer().unwrap();
        let blit = cb.blitCommandEncoder().unwrap();
        for (src, out) in staging.iter().zip(&dst) {
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(src, 0, out, 0, n * 12);
            }
        }
        blit.endEncoding();
        cb.encodeSignalEvent_value(&event, 1);
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(pending.wait_profiled(cb.GPUEndTime()).unwrap().0, expected);
    }

    #[test]
    fn weights_parse() {
        let t = parse_tza(WEIGHTS).unwrap();
        assert_eq!(t["dec_conv1a.weight"].dims, vec![32, 41, 3, 3]);
        assert_eq!(t.len(), 32);
    }
}
