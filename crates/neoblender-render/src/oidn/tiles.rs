//! Bounded synchronous Metal OIDN filters. Keep the same three RT networks
//! as the full film. OIDN's memory limit alone does not bound the amount
//! of work its Metal backend may encode into a single command buffer.
use super::{as_bytes, device_error, Api, GuideInputs, Guides, Handle, Key, Plan};
use std::ffi::c_void;

type Pixel = [f32; 3];

// A spatial budget, not a time guarantee. Keep the physical command guard
// active, including during first-use compilation inside the external library.
const SIDE: usize = 320;
const ALIGN: usize = 16;
const HALO: usize = crate::region::UNET_MARGIN as usize;
const _: () = assert!(SIDE >= 2 * HALO + 2 * ALIGN);

#[derive(Clone, Copy)]
struct Span {
    origin: usize,
    // Half-open interval owned by this window in local coordinates.
    begin: usize,
    end: usize,
}

struct Axis {
    width: usize,
    spans: Vec<Span>,
}

impl Axis {
    fn new(len: usize) -> Self {
        // Keep all windows the same size, including the last. Preserve the
        // full film's pooling phase even if OIDN pads from the trailing edge.
        let last = len.saturating_sub(SIDE).div_ceil(ALIGN) * ALIGN;
        let width = len - last;
        let step = width.saturating_sub(2 * HALO) / ALIGN * ALIGN;
        let mut spans = Vec::new();
        let mut origin = 0;
        loop {
            let next = (origin + step).min(last);
            spans.push(Span {
                origin,
                begin: if origin == 0 { 0 } else { HALO },
                end: if origin == last { width } else { next - origin + HALO },
            });
            if origin == last {
                break;
            }
            origin = next;
        }
        Self { width, spans }
    }
}

pub(super) struct Layout {
    w: usize,
    h: usize,
    x: Axis,
    y: Axis,
    scale: Option<u32>,
}

impl Layout {
    pub(super) fn new(kind: &str, key: Key) -> Option<Self> {
        let (w, h, quality, guides, albedo, normal, scale) = key;
        // 0 selects OIDN's default high quality. Other networks and the
        // CPU plan are independent of this Metal prefilter path.
        (kind == "metal"
            && matches!(quality, 0 | 6)
            && guides == Guides::Prefilter
            && albedo
            && normal
            && w.checked_mul(h)? > SIDE * SIDE)
            .then(|| Self {
                w,
                h,
                x: Axis::new(w),
                y: Axis::new(h),
                scale,
            })
    }

    pub(super) fn shape(&self) -> (usize, usize) {
        (self.x.width, self.y.width)
    }

    fn one_window(&self) -> Self {
        let (w, h) = self.shape();
        Self {
            w,
            h,
            x: Axis::new(w),
            y: Axis::new(h),
            scale: self.scale,
        }
    }

    fn collect(&self, mut filter: impl FnMut(usize, &mut [Pixel]) -> Option<()>) -> Option<Vec<Pixel>> {
        let (tw, th) = self.shape();
        let mut block = vec![[0.; 3]; tw * th];
        let mut frame = vec![[0.; 3]; self.w * self.h];
        for y in &self.y.spans {
            for x in &self.x.spans {
                let offset = y.origin * self.w + x.origin;
                filter(offset, &mut block)?;
                for row in y.begin..y.end {
                    let dst = offset + row * self.w;
                    let src = row * tw;
                    frame[dst + x.begin..dst + x.end].copy_from_slice(&block[src + x.begin..src + x.end]);
                }
            }
        }
        Some(frame)
    }

    fn gather(&self, source: &[Pixel], offset: usize, block: &mut [Pixel]) {
        for (row, line) in block.chunks_exact_mut(self.x.width).enumerate() {
            let start = offset + row * self.w;
            line.copy_from_slice(&source[start..start + self.x.width]);
        }
    }
}

// The caller holds the device mutex. The plan owns tile-sized buffers
// throughout each synchronous write, execution and readback.
pub(super) unsafe fn execute(
    api: &Api,
    dev: Handle,
    plan: &mut Plan,
    color: &[Pixel],
    albedo: &[Pixel],
    normal: &[Pixel],
    warm: bool,
) -> Option<Vec<Pixel>> {
    let layout = plan.tiles.as_mut()?;
    let [alb, nrm, rgb]: [Handle; 3] = plan.filters.as_slice().try_into().ok()?;
    let (ba, bn) = (plan.albedo?, plan.normal?);
    let scale = plan.key.6.map(f32::from_bits).unwrap_or_else(|| {
        if warm {
            1.0 // The synthetic black window has no luminance above the threshold.
        } else {
            crate::denoiser::oidn_autoexposure(layout.w, layout.h, color)
        }
    });
    if !scale.is_finite() || scale <= 0. {
        return None;
    }
    let verbose = neoblender_ir::envvar::var_os("DEBUG").is_some()
        || neoblender_ir::envvar::var_os("OIDN_DEBUG").is_some()
        || neoblender_ir::envvar::var("OIDN_VERIFY_GUIDES").as_deref() == Ok("1");
    // Set the actual full-frame scale once. Never let a tile meter its
    // own exposure or pre-multiply half precision network inputs on the host.
    if layout.scale != Some(scale.to_bits()) {
        (api.oidnSetFilterFloat?)(rgb, c"inputScale".as_ptr(), scale);
        (api.oidnCommitFilter)(rgb);
        if device_error(api, dev) {
            return None;
        }
        layout.scale = Some(scale.to_bits());
    }
    let window = warm.then(|| layout.one_window());
    let layout = window.as_ref().unwrap_or(layout);
    let (tw, th) = layout.shape();
    if verbose {
        eprintln!(
            "nb: OIDN Metal tiles={}x{} window={tw}x{th} halo={HALO} inputScale={scale} warm={warm}",
            layout.x.spans.len(),
            layout.y.spans.len()
        );
    }

    let upload = |buf, source: &[Pixel], offset, block: &mut [Pixel]| {
        layout.gather(source, offset, block);
        let (ptr, bytes) = as_bytes(block);
        (api.oidnWriteBuffer)(buf, 0, bytes, ptr);
        (!device_error(api, dev)).then_some(())
    };
    let dispatch = |filter, buf, block: &mut [Pixel]| {
        (api.oidnExecuteFilter)(filter);
        if device_error(api, dev) {
            return None;
        }
        (api.oidnReadBuffer)(buf, 0, std::mem::size_of_val(block), block.as_mut_ptr() as *mut c_void);
        (!device_error(api, dev)).then_some(())
    };
    // Each RT network sees its entire receptive field. Finish the guide
    // planes first, then gather the clean halo from neighbouring tiles too.
    // Chaining all three networks on one raw tile would need twice the halo.
    let guide = |name: &str, filter, buf, source: &[Pixel]| {
        if verbose {
            eprintln!("nb: OIDN Metal tiled pass={name}");
        }
        layout.collect(|offset, block| {
            upload(buf, source, offset, block)?;
            dispatch(filter, buf, block)
        })
    };
    let clean = match plan.guides.as_mut().and_then(|snapshot| snapshot.clean.take()) {
        Some(cached) => cached,
        None => GuideInputs {
            albedo: guide("albedo", alb, ba, albedo)?,
            normal: guide("normal", nrm, bn, normal)?,
        },
    };
    if verbose {
        eprintln!("nb: OIDN Metal tiled pass=color");
    }
    let result = layout.collect(|offset, block| {
        upload(plan.color, color, offset, block)?;
        upload(ba, &clean.albedo, offset, block)?;
        upload(bn, &clean.normal, offset, block)?;
        dispatch(rgb, plan.output, block)
    })?;
    if let Some(snapshot) = &mut plan.guides {
        snapshot.clean = Some(clean);
    }
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(w: usize, h: usize) -> Key {
        (w, h, 6, Guides::Prefilter, true, true, None)
    }

    #[test]
    fn warmup_covers_one_physical_window_per_network_without_resizing_the_film() {
        for (w, h) in [(321, 320), (1280, 720), (1920, 1080)] {
            let film = Layout::new("metal", key(w, h)).unwrap();
            let warm = film.one_window();
            assert_eq!(warm.shape(), film.shape());
            let mut dispatches = 0;
            for _ in 0..3 {
                let result = warm
                    .collect(|offset, block| {
                        assert_eq!(offset, 0);
                        assert_eq!(block.len(), warm.w * warm.h);
                        dispatches += 1;
                        Some(())
                    })
                    .unwrap();
                assert_eq!(result.len(), warm.w * warm.h);
            }
            assert_eq!(dispatches, 3);
            assert_eq!((film.w, film.h), (w, h));
            assert!(film.x.spans.len() * film.y.spans.len() > 1);
        }
    }

    #[test]
    fn only_large_accurate_metal_plans_change_shape() {
        let mut request = key(1280, 720);
        assert!(Layout::new("cpu", request).is_none());
        assert!(Layout::new("metal", key(SIDE, SIDE)).is_none());
        assert_eq!(Layout::new("metal", request).unwrap().shape(), (320, 320));
        let spring = Layout::new("metal", key(1920, 1080)).unwrap();
        assert_eq!(spring.shape(), (320, 312));
        assert_eq!(spring.x.spans.len() * spring.y.spans.len(), 112);
        request.2 = 0;
        request.6 = Some(0.25f32.to_bits());
        let layout = Layout::new("metal", request).unwrap();
        assert_eq!(layout.scale, request.6);
        request.2 = 4;
        assert!(Layout::new("metal", request).is_none());
        request.2 = 6;
        request.3 = Guides::Clean;
        assert!(Layout::new("metal", request).is_none());
    }

    #[test]
    fn every_pixel_has_one_owner_and_full_unet_context() {
        for len in 1..=4096 {
            let axis = Axis::new(len);
            assert!(axis.width <= SIDE);
            let mut next = 0;
            for span in axis.spans {
                assert_eq!(span.origin % ALIGN, 0);
                assert_eq!((len - span.origin - axis.width) % ALIGN, 0);
                assert_eq!(span.origin + span.begin, next);
                assert!(span.begin < span.end && span.end <= axis.width);
                assert!(span.origin == 0 || span.begin >= HALO);
                assert!(span.origin + axis.width == len || span.end + HALO <= axis.width);
                next = span.origin + span.end;
            }
            assert_eq!(next, len);
        }
    }

    #[test]
    fn clean_guide_halos_cross_window_boundaries_without_seams() {
        // A phase-sensitive stand-in for one network. Probe both extremes
        // of the receptive field and a coordinate pooled on the 16px grid.
        fn pass(src: &[Pixel], w: usize, h: usize) -> Vec<Pixel> {
            (0..src.len())
                .map(|i| {
                    let (x, y) = (i % w, i / w);
                    [
                        src[y.saturating_sub(94) * w + x.saturating_sub(94)][0],
                        src[(y + 94).min(h - 1) * w + (x + 94).min(w - 1)][1],
                        src[(y / 16 * 16) * w + x / 16 * 16][2],
                    ]
                })
                .collect()
        }
        let (w, h) = (651, 483);
        let layout = Layout::new("metal", key(w, h)).unwrap();
        let (tw, th) = layout.shape();
        let tiled = |src: &[Pixel]| {
            layout
                .collect(|offset, block| {
                    layout.gather(src, offset, block);
                    let output = pass(block, tw, th);
                    block.copy_from_slice(&output);
                    Some(())
                })
                .unwrap()
        };
        let pixels: Vec<_> = (0..w * h).map(|i| [i as f32; 3]).collect();
        let guides = tiled(&pixels);
        let full = pass(&pixels, w, h);
        assert_eq!(guides, full);
        assert_eq!(tiled(&guides), pass(&full, w, h));
    }

    #[test]
    fn stop_at_first_failed_window() {
        let layout = Layout::new("metal", key(1920, 1080)).unwrap();
        let mut calls = 0;
        assert!(layout
            .collect(|_, _| {
                calls += 1;
                (calls != 2).then_some(())
            })
            .is_none());
        assert_eq!(calls, 2);
    }
}
