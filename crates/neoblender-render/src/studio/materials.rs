//! Bind each material once per render, sharing decoded pixels across all
//! views of a sheet or movie. Material indices come from the same immutable
//! scene, including copies made for object-specific ray visibility.
use super::{AoPattern, Material, PackedTri, Scene};
use crate::textures::{LoadedMap, LoadedMaps, TextureLoader};
use std::sync::OnceLock;

#[derive(Default)]
pub(crate) struct StudioResources {
    pub(super) ao: AoPattern,
    pub(super) samples: super::StudioSamples,
    pub(super) views: usize,
    bindings: OnceLock<Bindings>,
}

impl StudioResources {
    pub(super) fn with_samples(samples: super::StudioSamples) -> Self {
        Self {
            samples,
            ..Default::default()
        }
    }

    pub(crate) fn prepare(&mut self, w: u32, h: u32) {
        self.ao.prepare(w, h);
    }

    pub(super) fn bindings(&self, scene: &Scene, materials: &[Material]) -> &Bindings {
        self.bindings.get_or_init(|| Bindings::load(scene, materials))
    }
}

pub(super) struct Textures {
    pub maps: LoadedMaps,
    // The path tracer doesn't need baked glTF AO. Studio should apply
    // it only to its approximation of indirect lighting.
    indirect: Option<LoadedMap>,
}

impl Textures {
    #[inline]
    pub fn ambient(&self, tri: &PackedTri, u: f32, v: f32) -> f32 {
        self.indirect.as_ref().map_or(1., |map| {
            let factor = map.at_hit(tri, u, v)[0];
            1. + (factor - 1.) * self.maps.ao_strength.clamp(0., 1.)
        })
    }
}

pub(super) struct Bindings {
    slots: Vec<Option<Box<Textures>>>,
    pub alpha: bool,
}

impl Bindings {
    pub fn load(scene: &Scene, materials: &[Material]) -> Self {
        let mut alpha = false;
        let has_maps = materials.iter().any(|m| m.maps.is_some());
        let mut slots = Vec::new();
        if has_maps {
            let mut loader = TextureLoader::default().with_scene(scene);
            slots = materials
                .iter()
                .map(|m| {
                    let spec = m.maps.as_ref()?;
                    let maps = loader.maps(spec);
                    alpha |= maps.has_alpha();
                    let indirect = spec
                        .ao
                        .as_ref()
                        .filter(|_| spec.ao_indirect_only && !spec.unlit)
                        .and_then(|a| loader.load(a));
                    Some(Box::new(Textures { maps, indirect }))
                })
                .collect();
        }
        // Existing transmissive glass uses an analytical reflection and
        // refraction approximation. Its display alpha is not a cutout.
        alpha |= materials.iter().any(|m| m.alpha < 1. && m.transmission <= 0.1);
        Self { slots, alpha }
    }

    #[inline]
    pub fn get(&self, mat: u32) -> Option<&Textures> {
        self.slots.get(mat as usize)?.as_deref()
    }

    #[inline]
    pub fn coverage<'a>(&'a self, tri: &'a PackedTri, materials: &'a [Material]) -> Option<Coverage<'a>> {
        let mat = &materials[tri.mat_idx as usize];
        if let Some(t) = self.get(tri.mat_idx).filter(|s| s.maps.has_alpha()) {
            Some(Coverage::Mapped(mat, &t.maps, tri))
        } else if mat.alpha < 1. && mat.transmission <= 0.1 {
            Some(Coverage::Uniform(mat.alpha.clamp(0., 1.)))
        } else {
            None
        }
    }
}

pub(super) enum Coverage<'a> {
    Mapped(&'a Material, &'a LoadedMaps, &'a PackedTri),
    Uniform(f32),
}

impl Coverage<'_> {
    #[inline]
    pub fn opacity(&self, bary: [f32; 3]) -> f32 {
        match self {
            Self::Mapped(m, map, t) => 1. - map.transparency(m, t, bary[1], bary[2]),
            Self::Uniform(a) => *a,
        }
    }
}
