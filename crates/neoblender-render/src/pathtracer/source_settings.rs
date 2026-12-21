//! One process per .blend in the integrated benchmark, like the other Metal
//! specializations. The production importer passes StillLimits separately.
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Source {
    pub indirect: f32,
    pub blur: f32,
    pub max: u32,
    pub glossy: u32,
    pub diffuse: u32,
    pub transmission: u32,
    pub volume: u32,
    pub transparent: u32,
}

impl Source {
    fn parse(text: &str) -> Option<Self> {
        let mut fields = text.split(',');
        let direct: f32 = fields.next()?.parse().ok()?;
        let settings = Self {
            indirect: fields.next()?.parse().ok()?,
            blur: fields.next()?.parse().ok()?,
            max: fields.next()?.parse().ok()?,
            glossy: fields.next()?.parse().ok()?,
            diffuse: fields.next()?.parse().ok()?,
            transmission: fields.next()?.parse().ok()?,
            volume: fields.next()?.parse().ok()?,
            transparent: fields.next()?.parse().ok()?,
        };
        // The wavefront product path has no direct clamp. Scenes using
        // one must use the prepared renderer; never silently drop it.
        (fields.next().is_none()
            && direct == 0.
            && (settings.indirect * 3.).is_finite()
            && settings.indirect >= 0.
            && settings.blur.is_finite()
            && settings.blur >= 0.
            && settings.max > 0
            && settings.volume <= 4
            && [
                settings.max,
                settings.glossy,
                settings.diffuse,
                settings.transmission,
                settings.transparent,
            ]
            .into_iter()
            .all(|n| n <= 63))
        .then_some(settings)
    }

    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub fn filter(self) -> f32 {
        if self.blur > 0. {
            self.blur.recip()
        } else {
            1.
        }
    }

    #[cfg(target_os = "macos")]
    pub fn definitions(self) -> String {
        format!(
            "#define NB_SCENE_GLOSSY {}u\n#define NB_SCENE_DIFFUSE {}u\n#define NB_SCENE_TRANS {}u\n\
             #define NB_SCENE_TRANSPARENT {}u\n#define NB_SCENE_CLAMP {:.9e}f\n#define NB_SCENE_FILTER {:.9e}f\n",
            self.glossy,
            self.diffuse,
            self.transmission,
            self.transparent,
            3. * self.indirect,
            self.filter()
        )
    }
}

pub(crate) fn source() -> Option<Source> {
    static SOURCE: OnceLock<Option<Source>> = OnceLock::new();
    *SOURCE.get_or_init(|| {
        let text = neoblender_ir::envvar::var("SCENE_TRANSPORT").ok()?;
        let s = Source::parse(&text).expect("unsupported saved transport");
        assert!(!super::physics_reference() && super::reciprocal_bsdf());
        assert_ne!(neoblender_ir::envvar::var("CAUSTICS_SHARP").as_deref(), Ok("1"));
        eprintln!("NB_SCENE_EFFECTIVE {text}");
        Some(s)
    })
}

#[test]
fn saved_profile_keeps_limits_separate_from_reciprocity() {
    let s = Source::parse("0,10,1,12,4,4,12,0,8").unwrap();
    assert_eq!((s.max, s.glossy, s.volume, s.transparent), (12, 4, 0, 8));
    let t = Source::parse("0,3.5,2,18,6,5,17,1,12").unwrap();
    assert_eq!((t.glossy, t.transmission, t.diffuse, t.volume), (6, 17, 5, 1));
    assert_eq!((t.indirect, t.filter()), (3.5, 0.5));
    for bad in ["5,10,1,12,4,4,12,0,8", "0,10,1,12,4,4,12,0", "0,NaN,1,12,4,4,12,0,8"] {
        assert!(Source::parse(bad).is_none());
    }
}
