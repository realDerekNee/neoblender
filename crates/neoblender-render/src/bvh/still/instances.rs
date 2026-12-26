//! Exact scene inputs for large rigid assemblies. In append_mesh the source
//! positions, triangle indices and world matrix determine all geometry,
//! including winding, f32 rounding and rejection of degenerate faces. Store
//! those inputs once per shared mesh plus one matrix per occurrence. The
//! actual shading records are always flattened again for the current edit.

use super::{max_direct, Bvh, PackedNode, PackedTri, MAX_PREDICTED};
use crate::bvh::reorder_in_place;
use neoblender_ir::{EvaluatedFrame, Scene, TriMesh};
use std::collections::HashMap;

pub(super) type Source<'a> = (&'a Scene, &'a EvaluatedFrame, &'a [String]);

#[derive(PartialEq)]
struct Placement {
    mesh: usize,
    world: [[u64; 4]; 4],
}

struct Geometry {
    positions: Box<[[u64; 3]]>,
    indices: Box<[[u32; 3]]>,
}

pub(super) struct Assembly<'a> {
    meshes: Vec<&'a TriMesh>,
    placements: Vec<Placement>,
    bytes: usize,
}

pub(super) struct Instanced {
    core: bool,
    meshes: Box<[Geometry]>,
    placements: Box<[Placement]>,
    order: Vec<u32>,
    nodes: Box<[PackedNode]>,
}

// For an affine transform with every coordinate and coefficient bounded
// by 2^60, |world position| < 2^122 and |edge| < 2^123 per component.
// Thus no nonfinite geometry can hide in a finite box. Test each source
// value once instead of rescanning hundreds of MB of packed instances.
fn bounded(v: &f64) -> bool {
    v.abs() <= (1u64 << 60) as f64
}

impl<'a> Assembly<'a> {
    pub(super) fn read((scene, frame, ids): Source<'a>, faces: usize, cap: usize) -> Option<Self> {
        if ids.len() < 2 || faces <= max_direct(cap) || faces > MAX_PREDICTED {
            return None;
        }
        // Reserve a lower bound for the order and a four-face-leaf tree
        // before allocating a table. Charge actual sizes after partitioning.
        let min_nodes = 2 * faces.div_ceil(4) - 1;
        let available = cap.checked_sub(faces * size_of::<u32>() + min_nodes * size_of::<PackedNode>())?;
        let mut bytes = size_of::<Instanced>().checked_add(ids.len().checked_mul(size_of::<Placement>())?)?;
        if bytes > available {
            return None;
        }
        let mut slots = HashMap::new();
        let mut meshes = Vec::new();
        let mut placements = Vec::with_capacity(ids.len());
        // IDs come from render_tris, already in flattening order, including
        // empty meshes. Assign mesh slots by first use, never by map order.
        for id in ids {
            let obj = scene.objects.get(id)?;
            if obj.rig_attach.is_some() {
                return None;
            }
            let world = &frame.object_world.get(id)?.cols;
            if world.map(|col| col[3]) != [0., 0., 0., 1.] || !world.iter().flatten().all(bounded) {
                return None;
            }
            let key = obj.mesh_id.as_str();
            let slot = if let Some(&i) = slots.get(key) {
                i
            } else {
                let mesh = scene.meshes.get(key)?;
                bytes = bytes
                    .checked_add(size_of::<Geometry>())?
                    .checked_add(size_of_val(mesh.positions.as_slice()))?
                    .checked_add(size_of_val(mesh.indices.as_slice()))?;
                if bytes > available
                    || !mesh.skin_joints.is_empty()
                    || !mesh.skin_weights.is_empty()
                    || !mesh.positions.iter().flatten().all(bounded)
                {
                    return None;
                }
                let i = meshes.len();
                slots.insert(key, i);
                meshes.push(mesh);
                i
            };
            placements.push(Placement {
                mesh: slot,
                world: world.map(|col| col.map(f64::to_bits)),
            });
        }
        (meshes.len() < placements.len()).then_some(Self {
            meshes,
            placements,
            bytes,
        })
    }

    pub(super) fn capture(self, tree: &Bvh, order: &mut Vec<u32>, core: bool, cap: usize) -> Option<Instanced> {
        if tree.nodes.len() > PackedNode::INDEX_MASK as usize + 1
            || self.bytes + order.capacity() * size_of::<u32>() + tree.nodes.len() * size_of::<PackedNode>() > cap
        {
            return None;
        }
        let nodes = PackedNode::collect(&tree.nodes)?;
        let meshes = self
            .meshes
            .into_iter()
            .map(|m| Geometry {
                positions: m.positions.iter().map(|v| v.map(f64::to_bits)).collect(),
                indices: m.indices.as_slice().into(),
            })
            .collect();
        // Leave the order untouched until capture succeeds so the generic
        // predictor can still be used when only its narrower order fits.
        Some(Instanced {
            core,
            meshes,
            placements: self.placements.into_boxed_slice(),
            order: std::mem::take(order),
            nodes,
        })
    }
}

impl Instanced {
    pub(super) fn matches(&self, assembly: &Assembly<'_>, faces: usize, core: bool) -> bool {
        self.core == core
            && self.order.len() == faces
            && self.placements.as_ref() == assembly.placements.as_slice()
            && self.meshes.len() == assembly.meshes.len()
            && self.meshes.iter().zip(&assembly.meshes).all(|(saved, current)| {
                saved.indices.as_ref() == current.indices.as_slice()
                    && saved
                        .positions
                        .iter()
                        .copied()
                        .eq(current.positions.iter().map(|v| v.map(f64::to_bits)))
            })
    }

    pub(super) fn restore(&self, mut tris: Vec<PackedTri>) -> Bvh {
        reorder_in_place(&mut tris, &mut self.order.clone());
        let nodes = PackedNode::expand(&self.nodes, &tris, self.core);
        Bvh { nodes, tris }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{tests::assert_same_tree, Cache, Snapshot, CAP};
    use super::*;
    use crate::bvh::render_tris;
    use neoblender_ir::{RigAttachment, SceneObject, Transform};
    use neoblender_kernel::{evaluate_frame, make_sphere};

    fn scene(count: usize, cuts: u32) -> Scene {
        let mut scene = Scene::default();
        scene.meshes.insert("ball".into(), make_sphere(1., cuts, cuts / 2));
        let side = (count as f64).sqrt().ceil();
        for i in 0..count {
            let pos = |q| (q - side * 0.5) * 2.4;
            let id = format!("orb_{i}");
            scene.objects.insert(
                id.clone(),
                SceneObject {
                    id,
                    mesh_id: "ball".into(),
                    material_id: "base".into(),
                    transform: Transform {
                        translation: [pos(i as f64 % side), pos((i as f64 / side).floor()), 1.],
                        ..Transform::default()
                    },
                    parent: None,
                    rig_attach: None,
                    visible: true,
                    collection: String::new(),
                    tags: Vec::new(),
                },
            );
        }
        scene
    }

    // Every cold and hot result must match a separate uncached build,
    // including the signed bits of all node bounds and triangle positions.
    fn verify(cache: &Cache, s: &Scene, core: bool, hit: bool) {
        let frame = evaluate_frame(s, 0.);
        let (raw, _, ids) = render_tris(s, &frame);
        let tree = if core {
            Bvh::build_impl::<true>(raw.clone(), None)
        } else {
            Bvh::build_impl::<false>(raw.clone(), None)
        };
        let (result, actual) = cache.build_from(raw, core, Some((s, &frame, &ids)));
        assert_eq!(actual, hit);
        assert_same_tree(result.tree(), &tree);
    }

    fn retained(cache: &Cache) -> Option<usize> {
        let guard = cache.last.lock().unwrap();
        let Snapshot::Instanced(plan) = guard.as_ref()? else {
            return None;
        };
        Some(
            size_of::<Instanced>()
                + plan.order.capacity() * size_of::<u32>()
                + size_of_val(plan.nodes.as_ref())
                + size_of_val(plan.placements.as_ref())
                + size_of_val(plan.meshes.as_ref())
                + plan
                    .meshes
                    .iter()
                    .map(|m| size_of_val(m.positions.as_ref()) + size_of_val(m.indices.as_ref()))
                    .sum::<usize>(),
        )
    }

    #[test]
    fn rigid_edits_keep_fresh_attributes_and_check_exact_inputs() {
        let mut s = scene(32, 8);
        let cache = Cache::new(32 << 10);
        verify(&cache, &s, false, false);
        assert!(retained(&cache).unwrap() <= cache.cap);

        s.materials.insert("gold".into(), Default::default());
        s.objects.get_mut("orb_8").unwrap().material_id = "gold".into();
        let m = s.meshes.get_mut("ball").unwrap();
        m.uvs = vec![[0.25, 0.75]; m.positions.len()];
        m.extra_uvs = vec![[0.3, 0.1]; m.positions.len()];
        m.source_normals = true;
        m.normals = vec![[0., 1., 0.]; m.positions.len()];
        verify(&cache, &s, false, true);

        // Source edits below f32 precision must not pass a rounded key.
        s.meshes.get_mut("ball").unwrap().positions[0][0] = -0.;
        verify(&cache, &s, false, false);
        s.meshes.get_mut("ball").unwrap().positions[0][2] = f64::from_bits(1f64.to_bits() + 1);
        verify(&cache, &s, false, false);
        s.meshes.get_mut("ball").unwrap().indices.swap(2, 5);
        verify(&cache, &s, false, false);
        verify(&cache, &s, false, true);
        verify(&cache, &s, true, false);

        let mut parent = s.objects["orb_1"].clone();
        parent.id = "parent".into();
        parent.visible = false;
        parent.transform.rotation_deg[1] = 39.;
        s.objects.get_mut("orb_5").unwrap().parent = Some(parent.id.clone());
        s.objects.insert(parent.id.clone(), parent);
        verify(&cache, &s, true, false);
        s.objects.get_mut("parent").unwrap().transform.scale[0] = -1.;
        verify(&cache, &s, true, false);
        verify(&cache, &s, true, true);
        s.objects.get_mut("orb_0").unwrap().transform.scale = [0.; 3];
        verify(&cache, &s, true, false);
        verify(&cache, &s, true, true);

        // A raw caller cannot reuse a proof supplied by an earlier scene.
        let raw = render_tris(&s, &evaluate_frame(&s, 0.)).0;
        assert!(!cache.build(raw, true).1);
    }

    #[test]
    fn exact_instance_budget_and_ineligible_inputs() {
        let mut s = scene(32, 8);
        let cache = Cache::new(32 << 10);
        verify(&cache, &s, false, false);
        let bytes = retained(&cache).unwrap();
        for cap in [bytes, bytes - 1] {
            let cache = Cache::new(cap);
            verify(&cache, &s, false, false);
            assert_eq!(retained(&cache).is_some(), cap == bytes);
        }
        let mut frame = evaluate_frame(&s, 0.);
        let (raw, _, ids) = render_tris(&s, &frame);
        let eligible =
            |s: &Scene, f: &EvaluatedFrame, ids: &[String]| Assembly::read((s, f, ids), raw.len(), cache.cap).is_some();
        assert!(!eligible(&s, &frame, &ids[..1]));
        assert!(eligible(&s, &frame, &ids[..]));
        s.meshes.get_mut("ball").unwrap().skin_weights.push([1., 0., 0., 0.]);
        assert!(!eligible(&s, &frame, &ids[..]));
        s.meshes.get_mut("ball").unwrap().skin_weights.clear();
        s.objects.get_mut("orb_0").unwrap().rig_attach = Some(RigAttachment {
            rig_id: "rig".into(),
            bone_name: None,
        });
        assert!(!eligible(&s, &frame, &ids[..]));
        s.objects.get_mut("orb_0").unwrap().rig_attach = None;
        frame.object_world.get_mut("orb_0").unwrap().cols[0][3] = 1.;
        assert!(!eligible(&s, &frame, &ids[..]));
        frame.object_world.remove("orb_0");
        assert!(!eligible(&s, &frame, &ids[..]));
        frame = evaluate_frame(&s, 0.);
        for x in [f64::NAN, f64::INFINITY, 1.0e20] {
            s.meshes.get_mut("ball").unwrap().positions[0][0] = x;
            assert!(!eligible(&s, &frame, &ids[..]));
        }
    }

    #[test]
    #[ignore = "holds two full dense trees for comparison"]
    fn dense_instance_grids_fit_the_production_budget() {
        for count in [840, 900] {
            let s = scene(count, 48);
            let cache = Cache::new(CAP);
            let frame = evaluate_frame(&s, 0.);
            let build = || {
                let (raw, _, ids) = render_tris(&s, &frame);
                assert_eq!(raw.len(), count * 2208);
                cache.build_from(raw, false, Some((&s, &frame, &ids)))
            };
            let (cold, first_hit) = build();
            assert!(!first_hit);
            let bytes = retained(&cache).unwrap();
            eprintln!("{count} spheres: {} nodes, {bytes} bytes", cold.tree().nodes.len());
            assert!(bytes <= CAP);
            let (warm, hit) = build();
            assert!(hit);
            assert_same_tree(cold.tree(), warm.tree());
        }
    }
}
