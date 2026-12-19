//! Unfiltered, time-indexed path packets for the opt-in film integrator.
use super::*;
use crate::pathtracer::Window;

pub(crate) const PACKET_BYTES: usize = 5 * 4 * 2;

#[repr(C)]
struct FootprintFilter {
    mass: [f32; 9],
    cells: u32,
    reserved: u32,
}

impl FootprintFilter {
    fn new(cells: u32) -> Self {
        debug_assert!(matches!(cells, 2 | 4 | 6));
        let mut mass = [0.; 9];
        // Integral of the blackman-harris sensor on [0,x], normalized
        // to unit mass on each half of the sensor footprint.
        let cdf = |x: f64| {
            let a = std::f64::consts::TAU / 3.;
            let h = a * x;
            (0.35875 * x + (0.48829 * h.sin() + 0.14128 * (2. * h).sin() / 2. + 0.01168 * (3. * h).sin() / 3.) / a)
                / (1.5 * 0.35875)
        };
        for (i, w) in mass.iter_mut().enumerate().take(cells as usize * 3 / 2) {
            *w = (cdf((i + 1) as f64 / cells as f64) - cdf(i as f64 / cells as f64)) as f32;
        }
        Self {
            mass,
            cells,
            reserved: 0,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pass {
    Full,
    Prefix,
    Complete,
}

pub(crate) struct Trace {
    pub(crate) anchor: Option<Camera>,
    visibility: Option<Pso>,
    classify: Option<Pso>,
    queue: Buffer,
    counts: Buffer,
    planes: usize,
    /// Indexed only for mixed quadrants. The optional first n words are
    /// a dense map, followed by exactly one packet per secondary layer.
    pub(crate) tails: Vec<Option<Buffer>>,
    pub(crate) bins: [usize; 4],
    filter: FootprintFilter,
    grid: Buffer,
    faces: Buffer,
    pub(crate) clips: Vec<serde_json::Value>,
    pub(crate) thirds: Vec<usize>,
    pub(crate) extras: Vec<usize>,
    pub(crate) refresh: Vec<f64>,
    angles: Buffer,
    pub(crate) visibility_seconds: f64,
    pso: Pso,
    pub(crate) ring: Buffer,
    size: [u32; 2],
    slots: usize,
    mode: u32,
    scheme: u32,
}

impl Trace {
    pub(crate) fn new(
        session: &GpuAnimSession,
        size: [u32; 2],
        slots: usize,
        mode: u32,
        scheme: u32,
    ) -> Result<Self, String> {
        let g = session.g;
        let raster = session.raster_lighting.iter().any(|x| *x != 0.);
        let pso = g.make_spec_pso_features(
            "transport_paths",
            session.has_transparent,
            false,
            session.has_transmission,
            session.texture_data.is_some(),
            raster,
            false,
            false,
            false,
            true,
            ShadeSpec::default(),
            false,
            false,
            0,
        )?;
        let visibility = if mode & 1024 != 0 {
            Some(g.make_spec_pso_features(
                "transport_visibility",
                session.has_transparent,
                false,
                session.has_transmission,
                session.texture_data.is_some(),
                raster,
                false,
                false,
                false,
                true,
                ShadeSpec::default(),
                false,
                false,
                0,
            )?)
        } else {
            None
        };
        let filter = FootprintFilter::new(if mode & (1 << 23) != 0 {
            6
        } else if mode & 4096 != 0 {
            2
        } else {
            4
        });
        let classify = if mode & 8192 != 0 {
            Some(g.make_plain_pso("transport_bins")?)
        } else {
            None
        };
        let compact = mode & (1 << 25) != 0;
        let clip = mode & (1 << 26) != 0;
        let planes = if classify.is_some() && !compact { 2 } else { 1 };
        let job_bytes = if mode & (1 << 27) != 0 {
            size[0] as usize * size[1] as usize * 12 * 4
        } else if classify.is_some() {
            size[0] as usize * size[1] as usize * (6 + usize::from(compact) + usize::from(clip)) * 4
        } else {
            4
        };
        // Reuse the unused end of the task buffer for a 256-ray endpoint
        // reference plus 4 strata x 3 groups x up to 4 native paths.
        let diagnostic = if scheme == 1 {
            size[0] as usize * size[1] as usize / 256 * 304 * 8
        } else {
            0
        };
        let queue = g
            .dev
            .newBufferWithLength_options(
                job_bytes + diagnostic,
                if diagnostic > 0 {
                    MTLResourceOptions::StorageModeShared
                } else {
                    MTLResourceOptions::StorageModePrivate
                },
            )
            .ok_or("optical queues")?;
        let counts = buf_with(&g.dev, &[0u32; 116]).ok_or("optical counts")?;
        let bytes = size[0] as usize * size[1] as usize * PACKET_BYTES * slots * planes;
        if bytes > g.dev.maxBufferLength() {
            return Err("transport ring exceeds Metal buffer limit".into());
        }
        let ring = g
            .dev
            .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModePrivate)
            .ok_or("transport ring allocation")?;
        let words = if visibility.is_some() {
            size[0] as usize * size[1] as usize * (filter.cells as usize / 2).pow(2)
        } else {
            1
        };
        let faces = g
            .dev
            .newBufferWithLength_options(
                if clip {
                    words * 24
                } else if matches!(scheme,40..=44|53..=57 | 60..=94) {
                    // One 32-bit Sobol key per native sensor.
                    words / 4
                } else if mode & (1 << 31) != 0 {
                    words / 16
                } else {
                    4
                },
                MTLResourceOptions::StorageModePrivate,
            )
            .ok_or("reflection faces")?;
        let angle_bytes = if mode & 32768 != 0 { words * 4 } else { 4 };
        let angles = g
            .dev
            .newBufferWithLength_options(angle_bytes, MTLResourceOptions::StorageModePrivate)
            .ok_or("angular grid allocation")?;
        let grid = g
            .dev
            .newBufferWithLength_options(words * 4, MTLResourceOptions::StorageModePrivate)
            .ok_or("optical grid allocation")?;
        Ok(Self {
            anchor: None,
            visibility,
            classify,
            queue,
            counts,
            planes,
            tails: vec![None; slots],
            bins: [0; 4],
            filter,
            grid,
            faces,
            clips: Vec::new(),
            thirds: Vec::new(),
            extras: Vec::new(),
            refresh: Vec::new(),
            angles,
            visibility_seconds: 0.,
            pso,
            ring,
            size,
            slots,
            mode,
            scheme,
        })
    }

    pub(crate) fn scratch_bytes(&self) -> usize {
        self.grid.length() + self.angles.length() + self.faces.length() + self.queue.length() + self.counts.length()
    }

    pub(crate) fn retained_bytes(&self) -> usize {
        self.ring.length() + self.tails.iter().flatten().map(|b| b.length()).sum::<usize>()
    }

    pub(crate) fn sample(
        &mut self,
        s: &mut GpuAnimSession,
        cam: &Camera,
        time: usize,
        count: u32,
        audit: Option<&std::path::Path>,
        phase: Pass,
    ) -> Result<(), String> {
        let [full_w, full_h] = self.size;
        let pixels = full_w as usize * full_h as usize;
        let offset = time % self.slots * pixels * PACKET_BYTES * self.planes;
        let g = s.g;
        let opaque = s.group_slot[0].or(s.group_slot[1]).ok_or("empty transport scene")?;
        let mask = s.group_slot[1].unwrap_or(opaque);
        self.visibility_seconds = 0.;
        self.bins = [0; 4];
        let separate = self.classify.is_some();
        let capacity = if self.mode & (1 << 27) != 0 { 3 } else { 2 };
        let diagnostic = pixels / 256 * 304 * 8;
        let fallback = matches!(self.scheme, 20..=27 | 45..=52 | 58 | 59);
        let completing = phase == Pass::Complete;
        if !completing {
            self.refresh.push(0.);
        }
        if audit.is_some() {
            // SAFETY: the previous launch has retired. The diagnostic is
            // restricted to 8-aligned sensors and a shared storage queue.
            unsafe {
                std::ptr::write_bytes(
                    self.queue
                        .contents()
                        .as_ptr()
                        .cast::<u8>()
                        .add(self.queue.length() - diagnostic),
                    0,
                    diagnostic,
                );
            }
        }
        for pass in 0usize..if audit.is_some() {
            6
        } else if separate {
            5
        } else {
            3
        } {
            if completing && !matches!(pass, 1 | 4) {
                continue;
            }
            let reference = pass == 5;
            self.filter.reserved = if completing && pass == 1 {
                99 // collect the already marked quadrants
            } else if matches!(self.scheme, 49..=52 | 58 | 59) {
                26 // same protection, two paths in all other quadrants
            } else if matches!(self.scheme, 45..=48) {
                25 // use the same footprint as wide160
            } else if (77..=82).contains(&self.scheme) {
                // Hold the sensor fixed across the two bounce budgets.
                // 75: stratified, 77: sparse extra, 72: sparse native net.
                [75, 77, 72][(self.scheme as usize - 77) % 3]
            } else if reference {
                2
            } else if audit.is_some() {
                1
            } else if self.scheme == 1 {
                0
            } else {
                self.scheme
            };
            let visibility = pass == 0;
            let classify = pass == 1;
            let b = pass.saturating_sub(2usize);
            let pso = if visibility {
                let Some(ps) = self.visibility.as_ref() else { continue };
                ps
            } else if classify {
                let Some(ps) = self.classify.as_ref() else { continue };
                // SAFETY: previous commands completed before this shared counter is cleared.
                unsafe {
                    std::ptr::write_bytes(self.counts.contents().as_ptr().cast::<u32>(), 0, 116);
                }
                ps
            } else {
                &self.pso
            };
            let queued = separate && pass >= 2 && !reference;
            let native = fallback && queued && b == 2;
            // A protected pixel can never be a temporal donor. A warm-up
            // slot needs only its invalid marker; it has no output of its own.
            if native && phase == Pass::Prefix {
                continue;
            }
            let count = if native {
                match self.scheme {
                    20 => 16,
                    21 | 23 => 24,
                    25 | 45 | 48..=50 => 40,
                    26 | 46 | 51 | 52 => 48,
                    47 => 56,
                    58 => 32,
                    59 => 28,
                    _ => 32,
                }
            } else if queued {
                let scale = if self.mode & (1 << 29) != 0 {
                    [1, 2, 2][b]
                } else if self.mode & 16384 != 0 {
                    [1, 4, 8][b]
                } else if self.mode & (1 << 21) != 0 {
                    [1, 2, 3][b]
                } else {
                    [1, 2, 4][b]
                };
                count * scale
            } else {
                count
            };
            let begin = std::time::Instant::now();
            let scale = if visibility { self.filter.cells / 2 } else { 1 };
            let entries = if queued { self.bins[b] } else { pixels };
            if entries == 0 {
                continue;
            }
            if pass >= 2 && !reference {
                self.bins[3] += entries * count as usize;
            }
            let [w, h] = if queued {
                [entries as u32, 1]
            } else {
                [full_w * scale, full_h * scale]
            };
            let mut commands = TraceCommands::default();
            // Split scanlines to keep the maximum number of paths in a command
            // bounded. Every command sees the original film coordinates.
            let rows = if visibility {
                (4_000_000 / w).max(1)
            } else {
                (1_600_000 / (count * w)).max(1)
            };
            let (span, step) = if queued { (w, 1_600_000 / count) } else { (h, rows) };
            for start in (0..span).step_by(step as usize) {
                let win = Window {
                    x: 0,
                    y: if queued { 0 } else { start },
                    w: if queued { step.min(w - start) } else { w },
                    h: if queued { 1 } else { rows.min(h - start) },
                    film_w: if queued { full_w } else { w },
                    film_h: if queued { full_h } else { h },
                };
                let seed = 15401u32.wrapping_add((time as u32).wrapping_mul(7919));
                let anchor = matches!(self.scheme,40..=44|53..=57 | 60..=94);
                let reference_cam = if visibility && anchor {
                    self.anchor.as_ref()
                } else {
                    None
                };
                let mut params = s.animation_params(cam, reference_cam, win, 0, count, count, seed, 0.);
                // Use the secondary camera only to address sample dimensions.
                params.has_cam_motion = 0;
                if let Some(c) = reference_cam {
                    params.right1[3] = c.half_w;
                    params.up1[3] = c.half_h;
                }
                params.sample_group = time as u32;
                if visibility && matches!(self.scheme, 53..=57 | 60..=94) {
                    // 4x4 probes. The angular classifier reads one site
                    // per quadrant plus the clamped border.
                    params.fwd1[3] = if self.scheme >= 77 && self.filter.cells == 4 {
                        2.
                    } else {
                        1.
                    };
                }
                params.guide_mode = self.mode;
                if native {
                    params.seed = 42u32.wrapping_add((time as u32).wrapping_mul(1009));
                }
                if matches!(self.scheme, 30..=33 | 77..=79 | 83..=94) {
                    params.max_bounce = params.max_bounce.min(3);
                }
                if matches!(self.scheme, 11 | 80..=82) {
                    params.max_bounce = params.max_bounce.min(2);
                }
                if self.scheme == 12 {
                    params.max_bounce = params.max_bounce.min(3);
                }
                // Test which job class benefits from a third bounce.
                if (self.scheme == 87 && b == 0) || (self.scheme == 88 && b != 0) {
                    params.max_bounce = params.max_bounce.min(2);
                }
                if queued {
                    params.sample_start = (capacity * b * pixels) as u32 + start;
                }
                if self.mode & 16 != 0 {
                    params.pixel_spread *= 2.;
                }
                let cb = g.queue.commandBuffer().ok_or("packet command")?;
                let enc = cb.computeCommandEncoder().ok_or("packet encoder")?;
                enc.setComputePipelineState(pso);
                // SAFETY: buffer(14) covers exactly a full 2x film in the bounded
                // ring. The queue is drained before slot reuse or a geometry refit.
                unsafe {
                    enc.setAccelerationStructure_atBufferIndex(Some(&s.accels[opaque]), 0);
                    enc.setAccelerationStructure_atBufferIndex(Some(&s.accels[mask]), 19);
                    enc.setBytes_length_atIndex(NonNull::from(&params).cast(), std::mem::size_of::<Params>(), 1);
                    for (b, i) in [
                        (&s.b_tris, 2),
                        (&s.b_triv, 3),
                        (&s.b_mats, 4),
                        (&s.b_objinv, 5),
                        (&s.b_lights, 6),
                        (&s.b_sel_cdf, 7),
                        (&s.b_sel_pdf, 8),
                        (&s.b_meshl, 9),
                        (&s.b_mesh_alias, 10),
                        (&s.b_t2m, 11),
                        (&s.b_env, 12),
                        (&s.b_env_alias, 13),
                        (&g.tab, 15),
                        (&g.sobol, 16),
                        (&g.ftab, 17),
                        (&s.b_p2t, 18),
                        (&s.b_partners, 30),
                    ] {
                        enc.setBuffer_offset_atIndex(Some(b), 0, i);
                    }
                    if visibility || classify {
                        enc.setBuffer_offset_atIndex(Some(&self.faces), 0, 13);
                    }
                    enc.setBuffer_offset_atIndex(Some(&self.grid), 0, 20);
                    let metadata = if anchor && queued { &self.faces } else { &self.angles };
                    enc.setBuffer_offset_atIndex(Some(metadata), 0, 29);
                    if !visibility {
                        enc.setBuffer_offset_atIndex(Some(&self.queue), 0, 22);
                        if classify {
                            enc.setBuffer_offset_atIndex(Some(&self.counts), 0, 28);
                        } else {
                            let tail = self.tails[time % self.slots].as_ref().unwrap_or(&self.counts);
                            enc.setBuffer_offset_atIndex(Some(tail), 0, 28);
                        }
                        enc.setBuffer_offset_atIndex(Some(&self.ring), offset, 14);
                        enc.setBytes_length_atIndex(
                            NonNull::from(&self.filter).cast(),
                            std::mem::size_of::<FootprintFilter>(),
                            21,
                        );
                    }
                    if let Some(t) = &s.texture_data {
                        for (i, b) in [&t.pixels, &t.desc, &t.mats, &t.uv, &t.scene].iter().enumerate() {
                            enc.setBuffer_offset_atIndex(Some(b), 0, 23 + i);
                        }
                    }
                }
                for a in &s.accels {
                    enc.useResource_usage(ProtocolObject::from_ref(&**a), MTLResourceUsage::Read);
                }
                for b in &s.vbufs {
                    enc.useResource_usage(ProtocolObject::from_ref(&**b), MTLResourceUsage::Read);
                }
                enc.dispatchThreads_threadsPerThreadgroup(
                    MTLSize {
                        width: win.w as usize,
                        height: win.h as usize,
                        depth: 1,
                    },
                    MTLSize {
                        width: if queued { 64 } else { 8 },
                        height: if queued { 1 } else { 8 },
                        depth: 1,
                    },
                );
                enc.endEncoding();
                cb.commit();
                commands.push(cb);
            }
            s.finish_trace(&commands).map_err(|e| e.to_string())?;
            if native && !completing {
                *self.refresh.last_mut().unwrap() = begin.elapsed().as_secs_f64();
            }
            if visibility || classify {
                self.visibility_seconds += begin.elapsed().as_secs_f64();
            }
            if classify {
                // SAFETY: all writes have completed. 116 words for counters and clipped geometry witnesses. Each
                // queue can contain at most three entries per quadrant.
                let result = unsafe { std::slice::from_raw_parts(self.counts.contents().as_ptr().cast::<u32>(), 116) };
                for (dst, &v) in self.bins[..3].iter_mut().zip(result) {
                    *dst = v as usize;
                }
                if completing {
                    if self.bins[2] > pixels || self.bins[0] + self.bins[1] != 0 {
                        return Err("invalid deferred path queue".into());
                    }
                    continue;
                }
                if self.mode & (1 << 26) != 0 {
                    let witnesses: Vec<Vec<f32>> = result[8..104]
                        .chunks_exact(8)
                        .take(result[6] as usize)
                        .map(|v| v.iter().map(|x| f32::from_bits(*x)).collect())
                        .collect();
                    self.clips
                        .push(serde_json::json!({"stages":&result[104..114],"changed":result[4],"delta":result[5],"cells":witnesses}));
                }
                let total: usize = self.bins[..3].iter().sum();
                self.thirds.push(result[114] as usize);
                let interleaved = (3..=12).contains(&self.scheme)
                    || matches!(self.scheme, 19 | 30 | 31 | 33 | 40 | 41 | 53..=57 | 60..=94);
                let min_occupied = if matches!(self.scheme, 34..=38 | 60..=94) {
                    pixels / 4
                } else if interleaved {
                    pixels / 2
                } else {
                    pixels
                };
                let complements = if self.mode & (1 << 25) != 0 {
                    result[3] as usize
                } else {
                    total.saturating_sub(pixels)
                };
                self.extras.push(complements);
                if !(min_occupied..=pixels).contains(&total.saturating_sub(complements)) || total > capacity * pixels {
                    return Err("invalid optical occupancy".into());
                }
                if self.mode & (1 << 25) != 0 {
                    let mixed = complements;
                    let capacity = tail_bytes(pixels, mixed);
                    let dst = &mut self.tails[time % self.slots];
                    if dst.as_ref().is_none_or(|b| b.length() < capacity) {
                        // The old slot is no longer inside the rolling window.
                        *dst = None;
                        *dst = Some(
                            g.dev
                                .newBufferWithLength_options(capacity, MTLResourceOptions::StorageModePrivate)
                                .ok_or("secondary layer allocation")?,
                        );
                    }
                }
            }
        }
        if let Some(path) = audit {
            use std::io::Write;
            // SAFETY: the diagnostic region is still owned by this trace and
            // all writers have retired before copying its bytes to the file.
            let buf = unsafe {
                std::slice::from_raw_parts(
                    self.queue
                        .contents()
                        .as_ptr()
                        .cast::<u8>()
                        .add(self.queue.length() - diagnostic),
                    diagnostic,
                )
            };
            std::fs::File::create_new(path.with_extension("rays"))
                .and_then(|mut f| f.write_all(buf))
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

fn tail_bytes(n: usize, mixed: usize) -> usize {
    // Align to 1 MiB to avoid reallocations as silhouettes move.
    let unit = 1 << 20;
    (n * 4 + mixed * PACKET_BYTES).div_ceil(unit) * unit
}

#[cfg(test)]
mod tests {
    use super::FootprintFilter;
    #[test]
    fn secondary_slot_covers_only_a_map_and_occupied_packets() {
        let n = 1920 * 1080 * 4;
        for count in [0, 1, 123456, n] {
            let bytes = super::tail_bytes(n, count);
            assert!(bytes >= n * 4 + count * 40 && bytes < n * 4 + count * 40 + (1 << 20));
        }
    }
    #[test]
    fn sensor_cell_mass_is_normalized_on_every_grid() {
        assert_eq!(std::mem::size_of::<FootprintFilter>(), 44);
        for cells in [2, 4, 6] {
            let filter = FootprintFilter::new(cells);
            let (used, padding) = filter.mass.split_at(3 * cells as usize / 2);
            assert!(used.iter().all(|x| *x > 0.));
            assert!(used.windows(2).all(|w| w[0] >= w[1]));
            assert!(padding.iter().all(|x| *x == 0.));
            assert!((used.iter().sum::<f32>() - 1.).abs() < 1e-6);
        }
    }
}
