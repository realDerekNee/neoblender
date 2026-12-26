//! Cache pre-look CPU images only while the pose and radiance inputs are
//! unchanged. The ordered writer applies film grain at each absolute frame.
use super::{PendingAnimFrame, Scene};
use crate::ImageBuffer;
use std::sync::Arc;

const PHASES: usize = 4;
const MAX_PIXELS: u64 = 32 * 1024 * 1024 / 4;

pub(super) struct Holds {
    slots: [Option<(u32, Arc<ImageBuffer>)>; PHASES],
    capacity: usize,
}

impl Holds {
    pub(super) fn new(scene: &Scene, pixels: u64, count: usize, locked: bool) -> Option<Self> {
        let period = if locked { 1 } else { PHASES };
        let capacity = (MAX_PIXELS.checked_div(pixels)? as usize).min(period);
        (count > period
            && capacity > 0
            && neoblender_ir::envvar::var_os("DUMP_AOV").is_none()
            && super::stable_movie_inputs(scene))
        .then(|| Self {
            slots: Default::default(),
            capacity,
        })
    }

    pub(super) fn get(&self, seed: u32) -> Option<Arc<ImageBuffer>> {
        self.slots[..self.capacity]
            .iter()
            .flatten()
            .find(|(previous, _)| *previous == seed)
            .map(|(_, image)| Arc::clone(image))
    }

    // Admit the earliest distinct phases. At UHD the byte budget fits
    // one, so keep that one instead of evicting it on every phase miss.
    pub(super) fn remember(&mut self, seed: u32, frame: PendingAnimFrame, continues: bool) -> PendingAnimFrame {
        if !continues {
            self.slots.fill(None);
            return frame;
        }
        let PendingAnimFrame::Ready(image) = frame else {
            return frame;
        };
        let Some(slot) = self.slots[..self.capacity].iter_mut().find(|s| s.is_none()) else {
            return PendingAnimFrame::Ready(image);
        };
        let image = Arc::new(image);
        *slot = Some((seed, Arc::clone(&image)));
        PendingAnimFrame::CpuHold(image)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image() -> PendingAnimFrame {
        PendingAnimFrame::Ready(ImageBuffer {
            width: 1,
            height: 1,
            rgba: vec![10, 20, 30, 255],
        })
    }

    #[test]
    fn cached_phases_require_an_exact_seed_and_reset_together() {
        let mut holds = Holds::new(&Scene::new(), 1, 5, false).unwrap();
        for phase in 0..4 {
            let seed = 42 + 17 * phase;
            let PendingAnimFrame::CpuHold(first) = holds.remember(seed, image(), true) else {
                panic!("missing hold");
            };
            assert!(holds.get(seed + 4).is_none());
            let mut displayed = holds.get(seed).unwrap();
            assert!(Arc::ptr_eq(&displayed, &first));
            Arc::make_mut(&mut displayed).rgba[0] = 99;
            assert_eq!(holds.get(seed).unwrap().rgba[0], 10);
        }
        holds.remember(42, image(), false);
        assert!((0..4).all(|i| holds.get(42 + 17 * i).is_none()));
    }

    #[test]
    fn partial_capacity_retains_the_first_matching_seed() {
        for capacity in 1..=4 {
            let mut holds = Holds::new(&Scene::new(), MAX_PIXELS / capacity, 10, false).unwrap();
            for i in 0..4 {
                let seed = 93 + i * 17;
                holds.remember(seed, image(), true);
                assert_eq!(holds.get(seed).is_some(), i < capacity as u32);
            }
            assert!(holds.get(93).is_some());
        }
        let locked = Holds::new(&Scene::new(), 3840 * 2160, 2, true).unwrap();
        assert_eq!(locked.capacity, 1);
    }

    #[test]
    fn oversized_short_and_file_dependent_clips_are_excluded() {
        let mut scene = Scene::new();
        for locked in [false, true] {
            assert!(Holds::new(&scene, MAX_PIXELS + 1, 9, locked).is_none());
            assert!(Holds::new(&scene, 0, 9, locked).is_none());
            assert!(Holds::new(&scene, 1, 1, locked).is_none());
        }
        assert!(Holds::new(&scene, 1, 4, false).is_none());
        scene.environment.hdri_path = Some("editable.hdr".into());
        assert!(!super::super::stable_movie_inputs(&scene));
        assert!(Holds::new(&scene, 1, 9, false).is_none());
        assert!(Holds::new(&scene, 1, 9, true).is_none());
    }
}
