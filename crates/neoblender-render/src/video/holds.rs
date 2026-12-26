//! A CPU hold caches exactly the four seed phases of one continuous pose.
//! The writer still applies the lens and film look to each output image.

use super::{PendingAnimFrame, Scene};
use crate::ImageBuffer;

const PHASES: usize = 4;
const MAX_PIXELS: u64 = 32 * 1024 * 1024 / (PHASES as u64 * 4);

#[derive(Default)]
pub(super) struct Holds {
    slots: [Option<(u32, ImageBuffer)>; PHASES],
}

impl Holds {
    pub(super) fn new(scene: &Scene, pixels: u64, count: usize) -> Option<Self> {
        (count > PHASES
            && pixels <= MAX_PIXELS
            && neoblender_ir::envvar::var_os("DUMP_AOV").is_none()
            && super::stable_movie_inputs(scene))
        .then(Self::default)
    }

    pub(super) fn get(&self, seed: u32) -> Option<ImageBuffer> {
        self.slots[seed as usize % PHASES]
            .as_ref()
            .filter(|(previous, _)| *previous == seed)
            .map(|(_, image)| image.clone())
    }

    // Copy the pre-look display image only when another identical pose
    // follows. Discard every phase on the last frame before any motion.
    pub(super) fn remember(&mut self, seed: u32, frame: &PendingAnimFrame, continues: bool) {
        if !continues {
            *self = Self::default();
            return;
        }
        let slot = &mut self.slots[seed as usize % PHASES];
        if slot.as_ref().is_some_and(|(previous, _)| *previous == seed) {
            return;
        }
        let image = match frame {
            PendingAnimFrame::Ready(image) => image,
            #[cfg(any(target_os = "macos", feature = "cuda"))]
            _ => return,
        };
        *slot = Some((seed, image.clone()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_phases_require_an_exact_seed_and_reset_together() {
        let mut holds = Holds::default();
        let image = PendingAnimFrame::Ready(ImageBuffer {
            width: 1,
            height: 1,
            rgba: vec![10, 20, 30, 255],
        });
        for phase in 0..4 {
            let seed = 42 + 17 * phase;
            holds.remember(seed, &image, true);
            assert!(holds.get(seed + 4).is_none());
            let mut displayed = holds.get(seed).unwrap();
            displayed.rgba[0] = 99;
            assert_eq!(holds.get(seed).unwrap().rgba[0], 10);
        }
        holds.remember(42, &image, false);
        assert!((0..4).all(|i| holds.get(42 + 17 * i).is_none()));
    }

    #[test]
    fn oversized_short_and_file_dependent_clips_are_excluded() {
        let mut scene = Scene::new();
        assert!(Holds::new(&scene, MAX_PIXELS + 1, 9).is_none());
        assert!(Holds::new(&scene, 1, 4).is_none());
        scene.environment.hdri_path = Some("editable.hdr".into());
        assert!(!super::super::stable_movie_inputs(&scene));
        assert!(Holds::new(&scene, 1, 9).is_none());
    }
}
