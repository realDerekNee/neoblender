//! Optional direct reader and line-oriented resident renderer for Blender captures.
use super::*;
use neoblender_render::{bvh::PackedTri, pathtracer::PreparedMetalStill};
use rayon::prelude::*;
use std::io::{BufRead, Write};

fn word(data: &[u8], i: usize) -> f32 {
    f32::from_le_bytes(data[4 * i..4 * i + 4].try_into().unwrap())
}

fn cross(e1: [f32; 3], e2: [f32; 3]) -> [f32; 3] {
    [0, 1, 2].map(|k| e1[(k + 1) % 3] * e2[(k + 2) % 3] - e1[(k + 2) % 3] * e2[(k + 1) % 3])
}

/// Reproduce triangle() rejection and triangle_points() rounding, including
/// the sign of zero. File order is also the AS primitive order.
pub fn positions(path: &Path) -> Vec<[[f32; 3]; 3]> {
    position_range(path, 0, None)
}

pub fn position_range(path: &Path, start: usize, end: Option<usize>) -> Vec<[[f32; 3]; 3]> {
    use std::os::unix::fs::FileExt;
    let file = fs::File::open(path).unwrap();
    let bytes = file.metadata().unwrap().len();
    // Later pwrite calls may still be extending the suffix. Only the
    // final publication requires an integral length for the entire file.
    assert!(bytes > 0 && bytes <= 6_000_000 * 36 && (end.is_some() || bytes % 36 == 0));
    const CHUNK: usize = 16384;
    let total = bytes as usize / 36;
    let stop = end.unwrap_or(total);
    assert!(start <= stop && stop <= total);
    let mut points = vec![[[0f32; 3]; 3]; stop - start];
    let counts: Vec<_> = points.par_chunks_mut(CHUNK).enumerate().map(|(i, dst)| {
        let offset = ((start + i * CHUNK) * 36) as u64;
        // SAFETY: tightly packed f32 triples, all bit patterns valid. The
        // read exclusively borrows this disjoint chunk until it returns.
        let raw = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), dst.len() * 36) };
        file.read_exact_at(raw, offset).unwrap();
        let mut written = 0;
        for j in 0..dst.len() {
            let [a, b, c] = dst[j];
            let edge = |p: [f32; 3]| [0, 1, 2].map(|k| p[k] - a[k]);
            let (e1, e2) = (edge(b), edge(c));
            let [x, y, z] = cross(e1, e2);
            if (x*x + y*y + z*z).sqrt() < 1e-12 {
                continue;
            }
            let add = |e: [f32; 3]| [0, 1, 2].map(|k| a[k] + e[k]);
            dst[written] = [a, add(e1), add(e2)];
            written += 1;
        }
        written
    }).collect();
    let mut len = 0;
    for (i, n) in counts.into_iter().enumerate() {
        if i*CHUNK != len {
            points.copy_within(i*CHUNK..i*CHUNK + n, len);
        }
        len += n;
    }
    points.truncate(len);
    points
}

// Same f32 edge/area test and f64 normalization as the authored-normal
// path of flatten_single_object. Never reconstruct vertices from edges
// when applying a translation: Blender has already rounded each corner.
fn triangle(b: &[u8], overlay: &[u8], mat_idx: u32, obj_idx: u32) -> Option<PackedTri> {
    let at = |i| [word(b, i), word(b, i + 1), word(b, i + 2)];
    let v0 = at(0);
    let edge = |i: usize| [0, 1, 2].map(|k| word(b, i + k) - v0[k]);
    let e1 = edge(8);
    let e2 = edge(16);
    let [x, y, z] = cross(e1, e2);
    let len = (x * x + y * y + z * z).sqrt();
    if len < 1e-12 {
        return None;
    }
    let geo_n = [x / len, y / len, z / len];
    let normal = |i| {
        let [a, b, c] = at(i).map(f64::from);
        let d = (a * a + b * b + c * c).sqrt();
        if d.is_finite() && d > 1e-12 {
            [a, b, c].map(|v| (v / d) as f32)
        } else {
            geo_n
        }
    };
    let uv = |i| [word(b, i), word(b, i + 1)];
    Some(PackedTri {
        v0,
        e1,
        e2,
        geo_n,
        n0: normal(3),
        n1: normal(11),
        n2: normal(19),
        uv0: uv(6),
        uv1: uv(14),
        uv2: uv(22),
        mat_idx,
        obj_idx,
        extra_uv: if overlay.is_empty() {
            [[0.; 2]; 3]
        } else {
            [0, 1, 2].map(|i| [word(overlay, i), 0.])
        },
    })
}

/// Launch once from the first closed mesh range after world publication.
/// A hint never substitutes for the renderer's environment identity check.
/// Join on input EOF too, before temporary source files can be removed.
#[derive(Default)]
pub struct WorldHint(Option<std::thread::JoinHandle<Result<(), String>>>);

impl WorldHint {
    pub fn try_start(&mut self, job: &Value, root: &Path) {
        if self.0.is_some() {
            return;
        }
        let path = root.join("world.ready");
        if path.is_file() {
            let mut scene = Scene::default();
            apply_world(root, &mut scene, &read_json(&path));
            milestone(job, "world_start");
            self.0 = Some(std::thread::spawn(move || {
                let start = Instant::now();
                let result = PreparedMetalStill::prewarm_world(&scene.environment);
                eprintln!("NB_STAGE world_prepare {:.6}", start.elapsed().as_secs_f64() * 1000.);
                result
            }));
        }
    }

    pub fn finish(&mut self) {
        if let Some(task) = self.0.take() {
            let start = Instant::now();
            task.join().unwrap().unwrap();
            eprintln!("NB_STAGE world_wait {:.6}", start.elapsed().as_secs_f64() * 1000.);
        }
    }
}

impl Drop for WorldHint {
    fn drop(&mut self) {
        if let Some(task) = self.0.take() {
            let _ = task.join();
        }
    }
}

/// Decode closed ranges while the graph still owns later draws. The temporary
/// object index stores the absolute source face (including rejected faces).
/// Only finish() can bind the final material order, overlay and object slots.
#[derive(Default)]
pub struct Prefix {
    count: usize,
    decoded: Vec<PackedTri>,
    points: Vec<[[f32; 3]; 3]>,
}

impl Prefix {
    fn append(&mut self, path: &Path, end: usize) {
        use std::os::unix::fs::FileExt;
        let file = fs::File::open(path).unwrap();
        assert!(self.count <= end && end <= 6_000_000);
        assert!(file.metadata().unwrap().len() >= end as u64 * 96);
        if self.count == end {
            return;
        }
        let mut buf = vec![0; 8192 * 96];
        for first in (self.count..end).step_by(8192) {
            let len = (end - first).min(8192) * 96;
            file.read_exact_at(&mut buf[..len], (first * 96) as u64).unwrap();
            self.decoded.extend(buf[..len].chunks_exact(96).enumerate().filter_map(|(i, b)| {
                triangle(b, &[], 0, (first + i) as u32)
            }));
        }
        self.count = end;
    }

    pub fn advance(&mut self, root: &Path, end: usize) {
        let begin = Instant::now();
        assert!(self.count < end && end <= 6_000_000);
        if self.count == 0 {
            // Reserve virtual address space only. Avoid moving an entire
            // multi-megabyte decoded stream when a late batch crosses a power of two.
            self.decoded.reserve(2_097_152);
            self.points.reserve(2_097_152);
        }
        let start = self.count;
        let ((), points) = rayon::join(
            || self.append(&root.join("geometry.bin"), end),
            || position_range(&root.join("positions.raw"), start, Some(end)),
        );
        self.points.extend(points);
        eprintln!("NB_STAGE prefix_decode {:.6}", begin.elapsed().as_secs_f64() * 1000.);
    }

    pub fn split_positions(&mut self) -> (Vec<[[f32; 3]; 3]>, usize) {
        (std::mem::take(&mut self.points), self.count)
    }

    pub fn finish(mut self, root: &Path, scene: &Scene, blocks: &[Value]) -> (Vec<PackedTri>, usize) {
        let mut slots = Vec::new();
        let mut end = 0;
        let mut offset = 0;
        for block in blocks {
            let name = block[0].as_str().unwrap();
            let m = scene.materials.keys().position(|k| k == name).unwrap() + 1;
            let mut n = block[1].as_u64().unwrap() as usize;
            assert!(n <= 6_000_000 - end);
            while n > 0 {
                let size = n.min(65536);
                let overlay = (block[2] == true).then_some(offset);
                slots.push((end, end + size, m as u32, overlay));
                if overlay.is_some() {
                    offset += 12 * size;
                }
                n -= size;
                end += size;
            }
        }
        let file = root.join("geometry.bin");
        assert_eq!(fs::metadata(&file).unwrap().len(), (end * 96) as u64);
        self.append(&file, end);
        let attrs = fs::read(root.join("overlay.bin")).unwrap();
        assert_eq!(offset, attrs.len());
        self.decoded.par_chunks_mut(8192).for_each(|chunk| {
            let mut index = slots.partition_point(|s| s.1 <= chunk[0].obj_idx as usize);
            for tri in chunk {
                let source = tri.obj_idx as usize;
                while slots[index].1 <= source {
                    index += 1;
                }
                let (start, _, mat, overlay) = slots[index];
                tri.mat_idx = mat;
                tri.obj_idx = index as u32;
                if let Some(base) = overlay {
                    let j = base + (source - start) * 12;
                    tri.extra_uv = [0, 1, 2].map(|i| [word(&attrs[j..], i), 0.]);
                }
            }
        });
        (self.decoded, slots.len())
    }
}

pub fn read(out: &Path, scene: &Scene, blocks: &[Value], first: usize, patch: bool) -> (Vec<PackedTri>, usize) {
    read_parts(out, scene, blocks, first, patch, None, &[])
}

pub fn read_parts(
    out: &Path,
    scene: &Scene,
    blocks: &[Value],
    first: usize,
    patch: bool,
    span: Option<[usize; 2]>,
    static_blocks: &[[usize; 3]],
) -> (Vec<PackedTri>, usize) {
    use std::os::unix::fs::FileExt;
    let file = fs::File::open(out.join(if patch { "patch.bin" } else { "geometry.bin" })).unwrap();
    let bytes = file.metadata().unwrap().len();
    assert!(bytes <= 6_000_000 * 96 && bytes % 96 == 0);
    let attr = if blocks.iter().any(|b| b[2] == true) {
        fs::read(out.join(if patch { "patch-overlay.bin" } else { "overlay.bin" })).unwrap()
    } else {
        Vec::new()
    };
    // Give each chunk its final range up front. FileExt reads at explicit
    // offsets, so workers share neither a file cursor nor an input buffer.
    let local = bytes as usize / 96;
    let mut extra = 0;
    let auxiliary = (!static_blocks.is_empty()).then(|| {
        assert!(!patch && span.is_some() && static_blocks.len() <= blocks.len());
        let input = fs::File::open(out.join("static.raw")).unwrap();
        let bytes = input.metadata().unwrap().len() as usize;
        assert!(bytes % 96 == 0 && bytes <= 6_000_000 * 96);
        let mut ranges = Vec::with_capacity(static_blocks.len());
        for &[index, start, n] in static_blocks {
            assert!(index < blocks.len() && start < bytes / 96 && n > 0 && n <= bytes / 96 - start);
            ranges.push((start, start + n));
            extra += n;
        }
        ranges.sort_unstable();
        assert!(ranges.windows(2).all(|p| p[0].1 <= p[1].0));
        input
    });
    let [at, length] = span.unwrap_or([local, 0]);
    assert!(local + extra <= 6_000_000 && at <= local + extra && length <= 6_000_000 - local - extra);
    let part = span.map(|_| {
        assert!(!patch && length > 0);
        let part = fs::File::open(out.join("collection.raw")).unwrap();
        assert_eq!(part.metadata().unwrap().len(), (length * 96) as u64);
        part
    });
    let capacity = local + length + extra;
    let mut tris = Vec::<PackedTri>::with_capacity(capacity);
    let mut remaining = &mut tris.spare_capacity_mut()[..capacity];
    let mut jobs = vec![];
    let (mut pos, mut offset, mut slot) = (0, 0, first);
    let mut spans = static_blocks.iter().peekable();
    let mut main_pos = 0;
    for (i, block) in blocks.iter().enumerate() {
        let material = block[0].as_str().unwrap();
        let mat = scene.materials.keys().position(|m| m == material).unwrap() + 1;
        let mut n = block[1].as_u64().unwrap() as usize;
        assert!(n <= remaining.len());
        // The splice must coincide with material block boundaries.
        if pos < at {
            assert!(pos + n <= at);
        }
        let (source, mut input) = if (at..at + length).contains(&pos) {
            assert!(pos + n <= at + length);
            (part.as_ref().unwrap(), pos - at)
        } else if spans.peek().is_some_and(|p| p[0] == i) {
            let &[_, start, count] = spans.next().unwrap();
            assert!(n == count && block[2] != true);
            (auxiliary.as_ref().unwrap(), start)
        } else {
            let start = main_pos;
            main_pos += n;
            assert!(main_pos <= local);
            (&file, start)
        };
        while n > 0 {
            let size = n.min(65536);
            let bytes = if block[2] == true { size * 12 } else { 0 };
            let (dst, rest) = remaining.split_at_mut(size);
            remaining = rest;
            jobs.push((
                pos,
                dst,
                offset,
                bytes != 0,
                mat as u32,
                slot as u32,
                source,
                input,
            ));
            input += size;
            slot += 1;
            pos += size;
            offset += bytes;
            n -= size;
        }
    }
    assert!(spans.next().is_none() && main_pos == local);
    assert_eq!((pos, offset), (capacity, attr.len()));
    let written: Vec<_> = jobs
        .into_par_iter()
        .map_init(Vec::new, |buf, (base, dst, start, over, m, o, source, input)| {
            let mut keep = 0;
            // Read at most 768 KiB per worker at once. Preserve the
            // original object index even across several IO operations.
            for first in (0..dst.len()).step_by(8192) {
                buf.resize((dst.len() - first).min(8192) * 96, 0);
                source.read_exact_at(buf, ((input + first) * 96) as u64).unwrap();
                for (i, corners) in buf.chunks_exact(96).enumerate() {
                    let j = start + 12 * (first + i);
                    let w = if over { &attr[j..j + 12] } else { &[] };
                    if let Some(t) = triangle(corners, w, m, o) {
                        dst[keep].write(t);
                        keep += 1;
                    }
                }
            }
            (base, keep)
        })
        .collect();
    // Most chunks need no copy. Compact only after a rejected triangle.
    let mut len = 0;
    let slots = tris.spare_capacity_mut();
    for (base, count) in written {
        if len != base {
            assert!(len < base);
            slots.copy_within(base..base + count, len);
        }
        len += count;
    }
    // SAFETY: each completed job initialized exactly its reported prefix
    // of its own disjoint slice. Indexed parallel collection preserved the
    // slice order. Compaction moves only initialized prefixes left, never
    // overwriting a later source. No slice survives this point, PackedTri
    // is Copy, and a failed read unwinds before publishing any length.
    unsafe { tris.set_len(len) };
    (tris, slot)
}

/// Decode source RGB while Blender translates other charts and geometry.
/// The manifest and image cache belong to a single fresh request.
pub fn register_colors(list: &Value) {
    let start = Instant::now();
    let files = list.as_array().unwrap();
    assert!(files.len() <= 64);
    let mut pixels = 0u64;
    for file in files {
        let (w, h) = (file["width"].as_u64().unwrap(), file["height"].as_u64().unwrap());
        assert!((1..=2048).contains(&w) && (1..=2048).contains(&h));
        pixels += w * h;
    }
    assert!(pixels <= 40 << 20);
    files.par_iter().for_each(|file| {
        let path = file["path"].as_str().unwrap();
        let input = fs::File::open(path).unwrap();
        let meta = input.metadata().unwrap();
        assert!(meta.is_file() && meta.len() <= 20 << 20);
        let mut decoder = png::Decoder::new(std::io::BufReader::new(input)).read_info().unwrap();
        let info = decoder.info();
        let (w, h) = (info.width, info.height);
        assert_eq!(file["width"], w);
        assert_eq!(file["height"], h);
        assert!(info.color_type == png::ColorType::Rgb && info.bit_depth == png::BitDepth::Eight);
        let n = (w * h) as usize;
        let mut rgb = vec![0; n * 3];
        assert_eq!(decoder.next_frame(&mut rgb).unwrap().buffer_size(), n * 3);
        let mut rgba = Vec::with_capacity(n * 4);
        for p in rgb.chunks_exact(3) {
            rgba.extend_from_slice(&[p[0], p[1], p[2], 255]);
        }
        neoblender_render::register_image(path, w, h, rgba).unwrap();
    });
    eprintln!("NB_STAGE color_count {}", files.len());
    eprintln!("NB_STAGE color_decode {:.6}", start.elapsed().as_secs_f64() * 1000.);
}

/// Read Blender's lossless TARGA_RAW directly. Preserve the exact RGB8
/// charts, their original UV orientation and the ordinary sRGB decode.
pub fn register(out: &Path, side: usize, count: usize, size: usize, widths: Option<&[Value]>) {
    assert!(matches!(side, 4 | 6) && count <= 16384);
    let prefix = if size == 384 { "tiles" } else { "mip" };
    let pages = count.div_ceil(side * side);
    if let Some(widths) = widths {
        assert!(size != 384 && widths.len() == pages);
    }
    (0..pages).into_par_iter().for_each(|index| {
        let size = widths.map_or(size, |v| {
            let n = v[index].as_u64().unwrap();
            assert!(n < 384);
            n as usize
        });
        register_page(out, side, count, size, prefix, index, None);
    });
}

fn register_page(
    out: &Path,
    side: usize,
    count: usize,
    size: usize,
    prefix: &str,
    index: usize,
    only: Option<usize>,
) -> std::collections::BTreeSet<String> {
    assert!(matches!(size, 48 | 96 | 128 | 144 | 160 | 192 | 224 | 256 | 384));
    let w = side * size;
    let tga = fs::read(out.join(format!("{prefix}{index}.tga"))).unwrap();
    assert_eq!((tga[1], tga[2], tga[16], tga[17] & 0x10), (0, 2, 24, 0));
    for i in [12, 14] {
        assert_eq!(u16::from_le_bytes([tga[i], tga[i + 1]]) as usize, w);
    }
    let image = &tga[18 + tga[0] as usize..];
    let mut paths = std::collections::BTreeSet::new();
    for k in 0..side * side {
        let id = index * side * side + k;
        if id >= count {
            break;
        }
        if only.is_some_and(|wanted| wanted != id) {
            continue;
        }
        let mut rgba = Vec::with_capacity(size * size * 4);
        for row in 0..size {
            let y = k / side * size + (size - 1 - row);
            let y = if tga[17] & 32 != 0 { w - 1 - y } else { y };
            let start = (y * w + k % side * size) * 3;
            for p in image[start..start + size * 3].chunks_exact(3) {
                rgba.extend_from_slice(&[p[2], p[1], p[0], 255]);
            }
        }
        let path = out.join(format!("map{id}.png")).to_str().unwrap().to_owned();
        neoblender_render::register_image(&path, size as u32, size as u32, rgba).unwrap();
        paths.insert(path);
    }
    paths
}

/// Multi-request processes cannot use a process-wide launch time.
pub fn launch_ns(job: &Value) -> Option<u128> {
    job["request_ns"]
        .as_u64()
        .map(u128::from)
        .or_else(|| std::env::var("NB_BENCH_LAUNCH_NS").ok().map(|v| v.parse().unwrap()))
}

/// Mild display-space unsharp mask for denoised, native-resolution charts.
/// Use one eighth of the residual from a 3x3 binomial low-pass. Limit each
/// channel to the observed neighbourhood, including at the image boundary.
/// Never cross an alpha edge or modify a linear film / live accumulation.
fn texture_detail(image: &mut neoblender_render::ImageBuffer) {
    let start = Instant::now();
    let (w, h) = (image.width as usize, image.height as usize);
    if w < 3 || h < 3 {
        return;
    }
    let input = image.rgba.clone();
    image.rgba.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        for (x, out) in row.chunks_exact_mut(4).enumerate() {
            if out[3] != 255 {
                continue;
            }
            let xs = [x.saturating_sub(1), x, (x + 1).min(w - 1)];
            let ys = [y.saturating_sub(1), y, (y + 1).min(h - 1)];
            let mut sums = [0i32; 3];
            let mut low = [255u8; 3];
            let mut high = [0u8; 3];
            for (i, py) in ys.into_iter().enumerate() {
                for (j, px) in xs.into_iter().enumerate() {
                    let offset = (py * w + px) * 4;
                    let sample = if input[offset + 3] == 255 { offset } else { (y * w + x) * 4 };
                    let weight = [1, 2, 1][i] * [1, 2, 1][j];
                    for c in 0..3 {
                        let v = input[sample + c];
                        sums[c] += i32::from(v) * weight;
                        low[c] = low[c].min(v);
                        high[c] = high[c].max(v);
                    }
                }
            }
            for c in 0..3 {
                let center = i32::from(out[c]);
                let quantized = (144 * center - sums[c] + 64) >> 7;
                out[c] = quantized.clamp(low[c].into(), high[c].into()) as u8;
            }
        }
    });
    eprintln!("NB_STAGE texture_detail {:.6}", start.elapsed().as_secs_f64() * 1000.);
}

/// Optional residual denoising of a *display* still. A 5x5 bilateral
/// filter attenuates low-contrast noise without crossing alpha edges.
/// Never fed back to the integrator, the material atlas or live buffers.
pub fn residual(image: &mut neoblender_render::ImageBuffer, job: &Value) {
    if job["texture_detail"] == true {
        assert!(job["source_colors"] == true && job["residual"] != true && job["ref"] == false && job["direct"] == true);
        return texture_detail(image);
    }
    if job["residual"] != true {
        return;
    }
    assert!(job["mip_size"].is_number() && job["ref"] == false && job["direct"] == true);
    let timer = Instant::now();
    let (w, h) = (image.width as usize, image.height as usize);
    if w < 3 || h < 3 {
        return;
    }
    let mirror = |i: isize, n: usize| {
        let idx = i.unsigned_abs();
        if idx >= n { 2 * (n - 1) - idx } else { idx }
    };
    let spatial: [f32; 9] = std::array::from_fn(|i| (-(i as f32) / (2. * 1.24 * 1.24)).exp());
    // Mean squared RGB distance. Beyond 5 sigma the omitted contribution
    // would be smaller than 1/32 of a code value even at maximum contrast.
    let range: [f32; 2701] = std::array::from_fn(|i| (-(i as f32) / (2. * 3. * 6. * 6.)).exp());
    let input = image.rgba.clone();
    image.rgba.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        for (x, out) in row.chunks_exact_mut(4).enumerate() {
            if out[3] != 255 {
                continue;
            }
            let mut total = [0f32; 3];
            let mut sum = 0.;
            for j in -2isize..=2 {
                let base = mirror(y as isize + j, h) * w;
                for i in -2isize..=2 {
                    let k = (base + mirror(x as isize + i, w)) * 4;
                    if input[k + 3] != out[3] {
                        continue;
                    }
                    let d2 = |c: usize| (input[k + c] as i32 - out[c] as i32).pow(2);
                    let dist = (d2(0) + d2(1) + d2(2)) as usize;
                    if let Some(weight) = range.get(dist) {
                        let weight = weight * spatial[(i*i+j*j) as usize];
                        sum += weight;
                        for c in 0..3 {
                            total[c] += weight * input[k + c] as f32;
                        }
                    }
                }
            }
            for c in 0..3 {
                out[c] = (total[c] / sum).round() as u8;
            }
        }
    });
    eprintln!("NB_STAGE residual_filter {:.6}", timer.elapsed().as_secs_f64() * 1000.);
}

pub fn refine(
    still: &mut PreparedMetalStill<'_>,
    out: &Path,
    job: &Value,
    spec: &Value,
    opts: &PathTraceOptions,
    filtered: &std::collections::BTreeSet<String>,
    elapsed: Option<f64>,
) -> Value {
    let side = job["atlas"].as_u64().unwrap() as usize;
    let count = spec["tiles"].as_u64().unwrap() as usize;
    println!(
        "PREVIEW {}",
        json!({"file_to_png_ms":elapsed,"mip_size":job["mip_size"]})
    );
    std::io::stdout().flush().unwrap();
    let begin = Instant::now();
    let mut pages = vec![];
    for n in 0..count.div_ceil(side * side) {
        let mut line = String::new();
        std::io::stdin().read_line(&mut line).unwrap();
        assert_eq!(line.trim().parse::<usize>().unwrap(), n);
        let paths = register_page(out, side, count, 384, "tiles", n, None);
        still.refresh_charts(&paths, filtered).unwrap();
        pages.push(begin.elapsed().as_secs_f64() * 1000.);
    }
    let (mut image, st) = still.render(opts.samples, opts.seed, opts.denoise).unwrap();
    residual(&mut image, job);
    image
        .save_png(&out.join(format!("{}-full.png", job["tag"].as_str().unwrap())))
        .unwrap();
    let ns = launch_ns(job).unwrap();
    let finish = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    json!({"file_to_full_ms":(finish-ns) as f64/1e6, "page_ms":pages,"device":st.device,"trace_ms":st.trace_ms,
           "denoiser":st.denoiser,"denoise_ms":st.denoise_ms})
}

fn patch(
    still: &mut PreparedMetalStill<'_>,
    out: &Path,
    scene: &Scene,
    spec: &Value,
    v: &Value,
    filtered: &std::collections::BTreeSet<String>,
) -> Result<usize, String> {
    let kind = v["kind"].as_str().ok_or("missing edit kind")?;
    match kind {
        "material" => still.edit_surface(
            v["name"].as_str().ok_or("material")?,
            serde_json::from_value(v["color"].clone()).map_err(|_| "color")?,
            serde_json::from_value(v["roughness"].clone()).map_err(|_| "roughness")?,
        )?,
        "camera" => still.edit_camera(
            serde_json::from_value(v["camera"].clone()).map_err(|_| "camera")?,
            serde_json::from_value(v["shift"].clone()).map_err(|_| "shift")?,
            v["near"].as_f64().ok_or("near")? as f32,
        )?,
        "light" => still.move_lamp(
            v["index"].as_u64().ok_or("index")? as usize,
            serde_json::from_value(v["light"].clone()).map_err(|_| "light")?,
            serde_json::from_value(v["axis"].clone()).map_err(|_| "axis")?,
        )?,
        "node" => {
            let id = v["tile"].as_u64().ok_or("missing chart")? as usize;
            let count = spec["tiles"].as_u64().ok_or("missing chart count")? as usize;
            if id >= count {
                return Err("invalid chart".into());
            }
            let paths = if v["restore"] == true {
                register_page(out, 4, count, 384, "tiles", id / 16, Some(id))
            } else {
                register_page(out, 1, count, 384, "patch", id, None)
            };
            still.refresh_charts(&paths, filtered)?;
        }
        "object" | "topology" => {
            let blocks = spec["blocks"].as_array().unwrap();
            let first = v["first"].as_u64().ok_or("first block")? as usize;
            let end = v["end"].as_u64().ok_or("end block")? as usize;
            let batch = blocks.get(first..end).ok_or("invalid block range")?;
            let slot = blocks[..first]
                .iter()
                .map(|b| (b[1].as_u64().unwrap() as usize).div_ceil(65536))
                .sum();
            if kind == "topology" {
                let updated = v["blocks"].as_array().ok_or("missing patch blocks")?;
                if batch.len() != 1
                    || updated.len() != 1
                    || batch[0][0] != updated[0][0]
                    || batch[0][1].as_u64().unwrap() > 65536
                    || updated[0][1].as_u64().unwrap() > 65536
                {
                    return Err("requires single-slot replacement".into());
                }
                let (tris, _) = read(out, scene, updated, slot, true);
                let n = tris.len();
                still.replace_world_block(slot as u32, tris)?;
                return Ok(n);
            }
            let (tris, last) = read(out, scene, batch, slot, true);
            still.edit_world_blocks(slot..last, &tris)?;
            return Ok(tris.len());
        }
        _ => return Err("unsupported edit".into()),
    }
    Ok(0)
}

pub fn serve(
    still: &mut PreparedMetalStill<'_>,
    out: &Path,
    scene: &Scene,
    spec: &Value,
    opts: &PathTraceOptions,
    filtered: &std::collections::BTreeSet<String>,
) {
    println!("READY");
    std::io::stdout().flush().unwrap();
    for (id, line) in std::io::stdin().lock().lines().enumerate() {
        let line = line.unwrap();
        let t = Instant::now();
        let change: Value = serde_json::from_str(&line).unwrap();
        let changed = patch(still, out, scene, spec, &change, filtered).unwrap();
        let patch_ms = t.elapsed().as_secs_f64() * 1000.;
        let (image, stats) = still.render(opts.samples, opts.seed, opts.denoise).unwrap();
        let png = out.join(format!("edit{id}.png"));
        image.save_png(&png).unwrap();
        println!(
            "FRAME {}",
            json!({"index":id,"dirty":changed,"patch_ms":patch_ms,
            "render_to_png_ms":t.elapsed().as_secs_f64()*1000.,"trace_ms":stats.trace_ms,
            "denoise_ms":stats.denoise_ms,"device":stats.device,"denoiser":stats.denoiser})
        );
        std::io::stdout().flush().unwrap();
    }
}

/// One stream owns at most one borrowed Scene and one set of GPU buffers.
/// Returning to the outer loop drops both before loading the next capture.
/// The device, compiled pipeline states and denoiser live across opens.
pub fn resident() {
    neoblender_render::prepare_persistent();
    loop {
        println!("READY");
        std::io::stdout().flush().unwrap();
        let mut line = String::new();
        if std::io::stdin().read_line(&mut line).unwrap() == 0 {
            return;
        }
        let job: Value = serde_json::from_str(&line).unwrap();
        assert!(job["keep_open"] == true && job["direct"] == true && job["runs"] == 1);
        assert!(job["ref"] == false && job["chunks"] == 1 && job["live"].is_null());
        if job["await_capture"] == true {
            assert!(job["stream_charts"] == true && job["mip_size"].is_u64() && job["request_ns"].is_u64());
        } else {
            assert!(job["atlas"].is_number() && job["mip_size"].is_null());
        }
        super::run_job(job);
        neoblender_render::clear_registered_images();
    }
}

/// A repeat always starts tracing at sample zero. Inputs can only be
/// replaced at a scene boundary after the host revalidates the manifest.
pub fn redraw(still: &mut PreparedMetalStill<'_>, out: &Path, opts: &PathTraceOptions, film: super::film::Exposure) {
    std::io::stdout().flush().unwrap();
    for line in std::io::stdin().lock().lines() {
        let request: Value = serde_json::from_str(&line.unwrap()).unwrap();
        if request["op"] == "close" {
            break;
        }
        assert_eq!(request["op"], "render");
        let seed = request["seed"].as_u64().unwrap();
        let spp = request["spp"].as_u64().unwrap();
        let tag = request["tag"].as_str().unwrap();
        assert!((1..=32).contains(&spp));
        assert!(!tag.is_empty() && tag.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-'));
        let start = Instant::now();
        let (image, stats) = still.render(spp as u32, seed, true).unwrap();
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        image.save_png(&out.join(format!("{tag}.png"))).unwrap();
        println!(
            "RESULT {}",
            json!({"refinement":null,"seeds":[seed],"load_ms":0.,"ms":[elapsed],
                   "trace_ms":[stats.trace_ms],"denoise_ms":[stats.denoise_ms],
                   "device":stats.device,"denoiser":stats.denoiser,"width":opts.width,
                   "exposure":film.view,"film_exposure":film.gain,"agx_exact":neoblender_render::tonemap::agx_is_exact()})
        );
        std::io::stdout().flush().unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_detail_clamps_extrema_and_respects_coverage() {
        let mut image = neoblender_render::ImageBuffer::new(5, 5, [40, 40, 40, 255]);
        image.rgba[0..4].copy_from_slice(&[230, 30, 240, 128]);
        image.rgba[4..8].copy_from_slice(&[20, 210, 90, 0]);
        image.rgba[48..51].fill(100);
        image.rgba[52..55].fill(200);
        let original = image.rgba.clone();
        texture_detail(&mut image);
        assert_eq!(&image.rgba[..8], &original[..8]);
        assert_eq!(&image.rgba[8..12], &[40, 40, 40, 255]);
        assert_eq!(&image.rgba[48..52], &[103, 103, 103, 255]);
        assert_eq!(&image.rgba[52..56], &[200, 200, 200, 255]);
        for p in image.rgba[8..].chunks_exact(4) {
            assert_eq!(p[3], 255);
            assert!(p[..3].iter().all(|v| (40..=200).contains(v)));
        }
    }

    #[test]
    fn residual_filter_preserves_edges_and_alpha_and_reduces_an_isolated_deviation() {
        let mut image = neoblender_render::ImageBuffer::new(7, 5, [32, 32, 32, 255]);
        image.rgba[0..4].copy_from_slice(&[29, 30, 31, 204]);
        image.rgba[4..7].fill(255);
        image.rgba[64..67].fill(37);
        let old = image.rgba.clone();
        residual(&mut image, &json!({}));
        assert_eq!(image.rgba, old);
        residual(&mut image, &json!({"residual":true,"direct":true,"ref":false,"mip_size":160}));
        assert_eq!(&image.rgba[..8], &old[..8]);
        assert!((32..37).contains(&image.rgba[64]));
        assert!(image.rgba.chunks_exact(4).skip(1).all(|p| p[3] == 255));
    }

    #[test]
    fn position_stream_rounds_as_edges_and_compacts_across_chunk_boundaries() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!("positions-test-{}", std::process::id()));
        let point = [-0.0f32, 1e8, 0., 1., 1., 0., 0., 0., 1.];
        let buf: Vec<_> = point.iter().flat_map(|p| p.to_le_bytes()).collect();
        let mut bytes = buf.repeat(16385);
        bytes[36..72].fill(0);
        fs::write(&path, &bytes).unwrap();
        let output = positions(&path);
        assert_eq!(output.len(), 16384);
        assert!(output.iter().all(|[a, b, _]| a[0].is_sign_negative() && b[1] == 0.));
        fs::write(&path, &bytes[..37]).unwrap();
        assert!(std::panic::catch_unwind(|| positions(&path)).is_err());
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn split_collection_keeps_full_slots_and_rejects_a_partial_block() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!("split-test-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let mut scene = Scene::default();
        scene.materials.clear();
        scene.materials.insert("a".into(), Material::default());
        let blocks = [json!(["a", 1]), json!(["a", 2]), json!(["a", 1])];
        let mut corners = vec![0u8; 96 * 4];
        for (i, t) in corners.chunks_exact_mut(96).enumerate() {
            t[32..36].copy_from_slice(&(1. + i as f32).to_le_bytes());
            t[68..72].copy_from_slice(&1f32.to_le_bytes());
        }
        fs::write(root.join("geometry.bin"), &corners).unwrap();
        let expected = read(&root, &scene, &blocks, 0, false);
        for [at, len] in [[0, 1], [1, 2], [3, 1]] {
            let mut main = corners.clone();
            let group: Vec<_> = main.drain(at * 96..(at + len) * 96).collect();
            fs::write(root.join("geometry.bin"), main).unwrap();
            fs::write(root.join("collection.raw"), group).unwrap();
            let actual = read_parts(&root, &scene, &blocks, 0, false, Some([at, len]), &[]);
            assert_eq!(format!("{actual:?}"), format!("{expected:?}"));
        }
        assert!(std::panic::catch_unwind(|| { read_parts(&root, &scene, &blocks, 0, false, Some([1, 1]), &[]) }).is_err());
        // The static file can be in a different order than the draw list.
        fs::write(root.join("geometry.bin"), []).unwrap();
        fs::write(root.join("collection.raw"), &corners[96..288]).unwrap();
        fs::write(root.join("static.raw"), [&corners[288..], &corners[..96]].concat()).unwrap();
        let load = |parts: &[[usize; 3]]| read_parts(&root, &scene, &blocks, 0, false, Some([1, 2]), parts);
        let actual = load(&[[0, 1, 1], [2, 0, 1]]);
        assert_eq!(format!("{actual:?}"), format!("{expected:?}"));
        for parts in [[[0, 1, 1], [2, 1, 1]], [[0, 1, 1], [2, 2, 1]], [[2, 0, 1], [0, 1, 1]]] {
            assert!(std::panic::catch_unwind(|| load(&parts)).is_err());
        }
        fs::remove_file(root.join("static.raw")).unwrap();
        fs::remove_file(root.join("geometry.bin")).unwrap();
        fs::remove_file(root.join("collection.raw")).unwrap();
        fs::remove_dir(root).unwrap();
    }

    #[test]
    fn chunked_reads_keep_overlay_and_object_slots_after_rejected_faces() {
        let target = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target");
        let root = target.join(format!("reader-test-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let mut scene = Scene::default();
        scene.materials.clear();
        scene.materials.insert("a".into(), Material::default());
        scene.materials.insert("b".into(), Material::default());
        let mut face = [0u8; 96];
        face[32..36].copy_from_slice(&1f32.to_le_bytes());
        face[68..72].copy_from_slice(&1f32.to_le_bytes());
        let mut raw = vec![0u8; 65539 * 96];
        let mut attrs = vec![0u8; 65537 * 12];
        for i in [0, 8192, 65535, 65536, 65538] {
            raw[i * 96..(i + 1) * 96].copy_from_slice(&face);
            if i < 65537 {
                attrs[12 * i..12 * i + 4].copy_from_slice(&(i as f32).to_le_bytes());
            }
        }
        // Non-dense, disjoint streamed batches. Cut through a material
        // block, a rejected face and a 65536 boundary. Overlay is bound late.
        fs::write(root.join("geometry.bin"), &raw).unwrap();
        fs::write(root.join("overlay.bin"), &attrs).unwrap();
        let points: Vec<_> = raw.chunks_exact(96)
            .flat_map(|t| t.chunks_exact(32).flat_map(|v| v[..12].iter().copied()))
            .collect();
        fs::write(root.join("positions.raw"), points).unwrap();
        fs::write(root.join("patch.bin"), raw).unwrap();
        fs::write(root.join("patch-overlay.bin"), attrs).unwrap();
        let blocks = [json!(["b", 65537, true]), json!(["a", 1]), json!(["a", 1])];
        let expected = read(&root, &scene, &blocks, 0, false);
        for cuts in [&[1, 8192, 65536][..], &[65539][..]] {
            let mut prefix = Prefix::default();
            for &end in cuts {
                prefix.advance(&root, end);
            }
            let (mut points, count) = prefix.split_positions();
            points.extend(position_range(&root.join("positions.raw"), count, None));
            assert_eq!(points, positions(&root.join("positions.raw")));
            let result = prefix.finish(&root, &scene, &blocks);
            assert_eq!(format!("{result:?}"), format!("{expected:?}"));
        }
        assert!(std::panic::catch_unwind(|| Prefix::default().advance(&root, 65540)).is_err());
        for file in ["positions.raw", "geometry.bin", "overlay.bin"] {
            fs::remove_file(root.join(file)).unwrap();
        }
        let (tris, end) = read(&root, &scene, &blocks, 8, true);
        fs::remove_file(root.join("patch.bin")).unwrap();
        fs::remove_file(root.join("patch-overlay.bin")).unwrap();
        fs::remove_dir(root).unwrap();
        assert_eq!(end, 12);
        let got: Vec<_> = tris.iter().map(|t| (t.mat_idx, t.obj_idx, t.extra_uv[0][0])).collect();
        assert_eq!(
            got,
            [(2, 8, 0.), (2, 8, 8192.), (2, 8, 65535.), (2, 9, 65536.), (1, 11, 0.)]
        );
    }

    #[test]
    fn direct_reader_matches_authored_normals_and_rejects_degenerate_faces() {
        let mut scene = Scene::default();
        scene.materials.clear();
        scene.materials.insert("paint".into(), Material::default());
        let mut mesh = TriMesh {
            source_normals: true,
            ..Default::default()
        };
        let mut corners = Vec::new();
        for i in 0..3 {
            let v = [[0.032, 0.7, 0.8], [0.26, -0.91, -1.0], [-0.42, 0.43, 0.37]][i];
            let n = [[0.2f32, 0.6, -1.0], [0., 0., 0.], [0.3, 0.4, 0.5]][i];
            let uv = [0.6, 0.4];
            mesh.positions.push(v.map(f64::from));
            mesh.normals.push(n.map(f64::from));
            mesh.uvs.push(uv.map(f64::from));
            mesh.extra_uvs.push([i as f64, 0.]);
            corners.extend(v.into_iter().chain(n).chain(uv).flat_map(f32::to_le_bytes));
        }
        mesh.indices.push([0, 1, 2]);
        let id = "test".to_string();
        scene.meshes.insert(id.clone(), mesh);
        scene.objects.insert(
            id.clone(),
            SceneObject {
                id: id.clone(),
                mesh_id: id,
                material_id: "paint".into(),
                visible: true,
                parent: None,
                rig_attach: None,
                collection: "test".into(),
                tags: vec![],
                transform: Default::default(),
            },
        );
        let (tris, _, _) = neoblender_render::bvh::flatten_scene_tris(&scene, &EvaluatedFrame::default());
        assert_eq!(tris.len(), 1);
        let overlay: Vec<_> = [0f32, 1., 2.].into_iter().flat_map(f32::to_le_bytes).collect();
        let actual = triangle(&corners, &overlay, 1, 0).unwrap();
        assert_eq!(format!("{actual:?}"), format!("{:?}", tris[0]));
        assert!(triangle(&[0; 96], &[], 1, 0).is_none());
    }
}
