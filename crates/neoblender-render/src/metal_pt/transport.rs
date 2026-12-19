//! Unfiltered, time-indexed path packets for the opt-in film integrator.
use super::*;
use crate::pathtracer::Window;

pub(crate) const PACKET_BYTES: usize = 5 * 4 * 2;

#[repr(C)]
struct FootprintFilter {
    mass: [f32; 6],
    cells: u32,
    reserved: u32,
}

impl FootprintFilter {
    fn new(cells: u32) -> Self {
        let mut mass = [0.; 6];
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

pub(crate) struct Trace {
    visibility: Option<Pso>,
    filter: FootprintFilter,
    grid: Buffer,
    pub(crate) visibility_seconds: f64,
    pso: Pso,
    pub(crate) ring: Buffer,
    size: [u32; 2],
    slots: usize,
    mode: u32,
}

impl Trace {
    pub(crate) fn new(session: &GpuAnimSession, size: [u32; 2], slots: usize, mode: u32) -> Result<Self, String> {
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
            )?)
        } else {
            None
        };
        let filter = FootprintFilter::new(if mode & 4096 != 0 { 2 } else { 4 });
        let bytes = size[0] as usize * size[1] as usize * PACKET_BYTES * slots;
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
        let grid = g
            .dev
            .newBufferWithLength_options(words * 4, MTLResourceOptions::StorageModePrivate)
            .ok_or("optical grid allocation")?;
        Ok(Self {
            visibility,
            filter,
            grid,
            visibility_seconds: 0.,
            pso,
            ring,
            size,
            slots,
            mode,
        })
    }

    pub(crate) fn sample(
        &mut self,
        s: &mut GpuAnimSession,
        cam: &Camera,
        time: usize,
        count: u32,
    ) -> Result<(), String> {
        let [full_w, full_h] = self.size;
        let offset = time % self.slots * (full_w as usize * full_h as usize * PACKET_BYTES);
        let g = s.g;
        let opaque = s.group_slot[0].or(s.group_slot[1]).ok_or("empty transport scene")?;
        let mask = s.group_slot[1].unwrap_or(opaque);
        self.visibility_seconds = 0.;
        for visibility in [true, false] {
            let pso = if visibility {
                let Some(ps) = self.visibility.as_ref() else { continue };
                ps
            } else {
                &self.pso
            };
            let begin = std::time::Instant::now();
            let scale = if visibility { self.filter.cells / 2 } else { 1 };
            let [w, h] = [full_w * scale, full_h * scale];
            let mut commands = TraceCommands::default();
            // Split scanlines to keep the maximum number of paths in a command
            // bounded. Every command sees the original film coordinates.
            let rows = if visibility {
                (4_000_000 / w).max(1)
            } else {
                (1_600_000 / (count * w)).max(1)
            };
            for y in (0..h).step_by(rows as usize) {
                let win = Window {
                    x: 0,
                    y,
                    w,
                    h: rows.min(h - y),
                    film_w: w,
                    film_h: h,
                };
                let seed = 15401u32.wrapping_add((time as u32).wrapping_mul(7919));
                let mut params = s.animation_params(cam, None, win, 0, count, count, seed, 0.);
                params.guide_mode = self.mode;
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
                    enc.setBuffer_offset_atIndex(Some(&self.grid), 0, 20);
                    if !visibility {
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
                        width: w as usize,
                        height: win.h as usize,
                        depth: 1,
                    },
                    MTLSize {
                        width: 8,
                        height: 8,
                        depth: 1,
                    },
                );
                enc.endEncoding();
                cb.commit();
                commands.push(cb);
            }
            commands.wait_checked()?;
            s.profile_trace(&commands);
            if visibility {
                self.visibility_seconds = begin.elapsed().as_secs_f64();
            }
        }
        Ok(())
    }
}
