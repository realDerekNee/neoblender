//! Reuse exact world-space triangle ranges within a short batch of poses.
//! This has the same rounding and crease decisions as independent stills,
//! even when a moving object changes winding or loses degenerate faces.
use super::{append_mesh, render_tris, EvaluatedFrame, Material, PackedTri, Scene};
use std::{borrow::Cow, collections::BTreeSet, ops::Range};

/// World-space chunks follow the projection chunk boundaries. Unchanged
/// chunks borrow the batch's first pose. A changed face count falls back
/// to a contiguous, freshly ordered stream so primitive IDs never drift.
pub(crate) struct Triangles<'a> {
    base: Cow<'a, [PackedTri]>,
    patches: Vec<Vec<PackedTri>>,
}

impl<'a> Triangles<'a> {
    pub(crate) const CHUNK: usize = 2048;

    pub(crate) fn borrowed(base: &'a [PackedTri]) -> Self {
        Self {
            base: Cow::Borrowed(base),
            patches: Vec::new(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.base.len()
    }

    pub(crate) fn chunks(&self) -> usize {
        self.len().div_ceil(Self::CHUNK)
    }

    #[inline]
    pub(crate) fn patch(&self, i: usize) -> Option<&[PackedTri]> {
        self.patches.get(i).filter(|p| !p.is_empty()).map(Vec::as_slice)
    }

    pub(crate) fn chunk(&self, i: usize) -> &[PackedTri] {
        self.patch(i).unwrap_or_else(|| {
            let start = i * Self::CHUNK;
            &self.base[start..(start + Self::CHUNK).min(self.len())]
        })
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &PackedTri> {
        (0..self.chunks()).flat_map(|i| self.chunk(i))
    }

    pub(crate) fn object(&self, id: usize) -> impl Iterator<Item = &PackedTri> {
        // Stable patches preserve object indices. Reordered streams own
        // their new base, so the binary search is correct for either case.
        let first = self.base.partition_point(|tri| (tri.obj_idx as usize) < id);
        (first..self.len())
            .map(|i| &self[i])
            .take_while(move |tri| tri.obj_idx as usize == id)
    }

    pub(crate) fn shares(&self, base: &[PackedTri]) -> bool {
        std::ptr::eq(&*self.base, base)
    }
}

impl std::ops::Index<usize> for Triangles<'_> {
    type Output = PackedTri;
    #[inline]
    fn index(&self, i: usize) -> &Self::Output {
        if let Some(patch) = self.patch(i / Self::CHUNK) {
            &patch[i % Self::CHUNK]
        } else {
            &self.base[i]
        }
    }
}

struct Change<'a> {
    id: &'a str,
    object: &'a neoblender_ir::SceneObject,
    mesh: &'a neoblender_ir::TriMesh,
    index: u32,
    material: u32,
    range: Range<usize>,
}

pub(crate) struct FrameBatch<'a> {
    scene: &'a Scene,
    frames: Vec<&'a EvaluatedFrame>,
    base: Vec<PackedTri>,
    materials: Vec<Material>,
    changed: Vec<Change<'a>>,
}

impl<'a> FrameBatch<'a> {
    pub(crate) fn prepare(scene: &'a Scene, frames: impl ExactSizeIterator<Item = &'a EvaluatedFrame>) -> Option<Self> {
        if frames.len() < 3 || scene.objects.len() < 2 {
            return None;
        }
        let frames: Vec<_> = frames.collect();
        let first = frames[0];
        let limit = (scene.objects.len() / 2).min(256);
        let mut dirty = BTreeSet::new();
        for &fr in &frames[1..] {
            if fr.bone_world != first.bone_world || fr.object_world.len() != first.object_world.len() {
                return None;
            }
            for ((key, world), (k, v)) in first.object_world.iter().zip(&fr.object_world) {
                if key != k {
                    return None;
                }
                if world != v {
                    dirty.insert(key.as_str());
                    if dirty.len() > limit {
                        return None;
                    }
                }
            }
        }
        let mut total = 0;
        let mut changed = Vec::new();
        let mut moving = 0;
        let mut idx = 0;
        for (id, object) in &scene.objects {
            if !object.visible {
                continue;
            }
            let Some(mesh) = scene.meshes.get(&object.mesh_id) else {
                continue;
            };
            total += mesh.indices.len();
            if dirty.contains(id.as_str()) {
                moving += mesh.indices.len();
                changed.push(Change {
                    id,
                    object,
                    mesh,
                    index: idx,
                    material: 0,
                    range: 0..0,
                });
            }
            idx += 1;
        }
        if total < 4096 || moving > total / 2 {
            return None;
        }
        let (base, materials, _) = render_tris(scene, first);
        for job in &mut changed {
            let start = base.partition_point(|t| t.obj_idx < job.index);
            let end = base.partition_point(|t| t.obj_idx <= job.index);
            // No reference face means no known material slot. A zero-scale
            // object could become visible later, so use full extraction.
            job.material = base.get(start..end)?.first()?.mat_idx;
            job.range = start..end;
        }
        Some(Self {
            scene,
            frames,
            base,
            materials,
            changed,
        })
    }

    pub(crate) fn static_chunks(&self) -> Vec<bool> {
        let mut stable = vec![true; self.base.len().div_ceil(Triangles::CHUNK)];
        for job in &self.changed {
            stable[job.range.start / Triangles::CHUNK..job.range.end.div_ceil(Triangles::CHUNK)].fill(false);
        }
        stable
    }

    pub(crate) fn materials(&self) -> &[Material] {
        &self.materials
    }

    pub(crate) fn base(&self) -> &[PackedTri] {
        &self.base
    }

    pub(crate) fn geometry(&self, i: usize) -> (Triangles<'_>, &[Material]) {
        let frame = self.frames[i];
        let mut tris = Triangles::borrowed(&self.base);
        if i == 0 || self.changed.is_empty() {
            return (tris, &self.materials);
        }

        // Generate moving faces once per object. Most rigid edits leave
        // the number of nondegenerate faces unchanged, including mirrors.
        let mut updates = Vec::new();
        let mut aligned = true;
        for job in &self.changed {
            if frame.object_world.get(job.id) == self.frames[0].object_world.get(job.id) {
                continue;
            }
            let mut faces = Vec::with_capacity(job.range.len());
            append_mesh(
                self.scene,
                frame,
                job.id,
                job.object,
                job.mesh,
                job.material,
                job.index,
                None,
                &mut faces,
            );
            aligned &= faces.len() == job.range.len();
            updates.push((job.range.clone(), faces));
        }
        if updates.is_empty() {
            return (tris, &self.materials);
        }
        if !aligned {
            let size = updates
                .iter()
                .fold(self.base.len(), |n, (range, faces)| n - range.len() + faces.len());
            let mut out = Vec::with_capacity(size);
            let mut start = 0;
            for (range, faces) in updates {
                out.extend_from_slice(&self.base[start..range.start]);
                out.extend_from_slice(&faces);
                start = range.end;
            }
            out.extend_from_slice(&self.base[start..]);
            tris.base = Cow::Owned(out);
        } else {
            tris.patches.resize_with(tris.chunks(), Vec::new);
            for (range, faces) in updates {
                let mut start = range.start;
                while start < range.end {
                    let chunk = start / Triangles::CHUNK;
                    let first = chunk * Triangles::CHUNK;
                    let stop = (first + Triangles::CHUNK).min(self.base.len());
                    let end = stop.min(range.end);
                    let patch = &mut tris.patches[chunk];
                    if patch.is_empty() {
                        patch.extend_from_slice(&self.base[first..stop]);
                    }
                    patch[start - first..end - first].copy_from_slice(&faces[start - range.start..end - range.start]);
                    start = end;
                }
            }
        }
        (tris, &self.materials)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bvh::flatten_scene_tris;
    use neoblender_ir::{Mat4, RayVisibility, Vec3};

    #[test]
    fn render_copy_skips_retired_maps_without_changing_material_indices() {
        let mut session = neoblender_dsl::SceneSession::new();
        session.scene.images.insert("ink", 1, 1, vec![255; 4]).unwrap();
        session
            .eval_script(
                r#"a=cube(1)|mat("print",base_color_map="ink")
b=cube(1)|mat("gold")
hide(a)"#,
                false,
            )
            .unwrap();
        let scene = &mut session.scene;
        let frame = neoblender_kernel::evaluate_frame(scene, 0.);
        let (tris, mats, ids) = render_tris(scene, &frame);
        let (original, palette, names) = flatten_scene_tris(scene, &frame);
        assert_eq!(ids, names);
        assert_eq!(tris.len(), original.len());
        assert!(!tris.is_empty());
        assert_eq!(mats.len(), palette.len());
        assert!(palette.iter().any(|m| m.maps.is_some()));
        assert!(mats.iter().all(|m| m.maps.is_none()));
        for (a, b) in tris.iter().zip(&original) {
            assert_eq!(a.mat_idx, b.mat_idx);
        }
        scene.objects.get_mut("a").unwrap().visible = true;
        let frame = neoblender_kernel::evaluate_frame(scene, 0.);
        assert_eq!(render_tris(scene, &frame).1, palette);
    }

    #[test]
    fn changing_mesh_lengths_and_mirrors_match_independent_frames() {
        let mut session = neoblender_dsl::SceneSession::new();
        session
            .eval_script(
                "a=box(1,1,1)|mat(\"gold\")\nb=sphere(2,64,48)\nc=cyl(1,2,48)|mat(\"gold\")\nd=box(1,2,3)",
                true,
            )
            .unwrap();
        let scene = &mut session.scene;
        scene.ray_visibility.insert(
            "c".into(),
            RayVisibility {
                shadow: false,
                ..Default::default()
            },
        );
        let original = neoblender_kernel::evaluate_frame(scene, 0.);
        let mut frames = vec![original.clone(); 5];
        for (i, s) in [1., 0., -1., 2.7, 1.].into_iter().enumerate() {
            let f = &mut frames[i];
            f.object_world.insert("a".into(), Mat4::from_scale(Vec3::new(s, s, s)));
            f.object_world.insert(
                "c".into(),
                Mat4::from_translation(Vec3::new((i % 3) as f64 - 1., 0., 0.))
                    .mul(&Mat4::from_scale(Vec3::new(1., 1., s))),
            );
        }
        let batch = FrameBatch::prepare(scene, frames.iter()).unwrap();
        assert_eq!(batch.changed.len(), 2);
        for (i, fr) in frames.iter().enumerate() {
            let (tris, mats) = batch.geometry(i);
            let (expected, styles, _) = flatten_scene_tris(scene, fr);
            assert_eq!(mats, styles);
            assert_eq!(tris.len(), expected.len());
            for (j, (x, y)) in tris.iter().zip(expected.iter()).enumerate() {
                assert_eq!(x, y, "frame {i} face {j}");
            }
        }
        frames.swap(0, 1);
        assert!(FrameBatch::prepare(scene, frames.iter()).is_none());
        frames.swap(0, 1);
        frames[1]
            .bone_world
            .insert(("rig".into(), "joint".into()), (Mat4::IDENTITY, [0.; 3], [1.; 3]));
        assert!(FrameBatch::prepare(scene, frames.iter()).is_none());
        frames[1].bone_world.clear();
        frames[1].object_world.remove("c");
        assert!(FrameBatch::prepare(scene, frames.iter()).is_none());
    }
}
