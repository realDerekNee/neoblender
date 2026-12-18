//! Unfiltered, time-indexed path packets for the opt-in film integrator.
use super::*;
use crate::pathtracer::Window;

pub(crate) const PACKET_BYTES: usize = 5 * 4 * 2;

pub(crate) struct Trace {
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
        let bytes = size[0] as usize * size[1] as usize * PACKET_BYTES * slots;
        if bytes > g.dev.maxBufferLength() {
            return Err("transport ring exceeds Metal buffer limit".into());
        }
        let ring = g
            .dev
            .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModePrivate)
            .ok_or("transport ring allocation")?;
        Ok(Self {
            pso,
            ring,
            size,
            slots,
            mode,
        })
    }

    pub(crate) fn sample(&self, s: &mut GpuAnimSession, cam: &Camera, time: usize, count: u32) -> Result<(), String> {
        let [w, h] = self.size;
        let offset = time % self.slots * (w as usize * h as usize * PACKET_BYTES);
        let g = s.g;
        let opaque = s.group_slot[0].or(s.group_slot[1]).ok_or("empty transport scene")?;
        let mask = s.group_slot[1].unwrap_or(opaque);
        let mut commands = TraceCommands::default();
        // Split scanlines to keep the maximum number of paths in a command
        // bounded. Every command sees the original film coordinates.
        let rows = (1_600_000 / (count * w)).max(1);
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
            enc.setComputePipelineState(&self.pso);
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
                enc.setBuffer_offset_atIndex(Some(&self.ring), offset, 14);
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
        Ok(())
    }
}
