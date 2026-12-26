//! Reuse exact SAH subtrees in a CPU movie. The upper part of the tree
//! is rebuilt on every change. A cached branch stores the complete input
//! order at its boundary and the output permutation, never old shading data.
use super::{flatten_single_object, render_tris, reorder_in_place, BuildPrim, Bvh, BvhNode, CpuBvh, PackedTri};
use neoblender_ir::{EvaluatedFrame, Material, Scene};

pub(crate) const MIN: usize = 32_768;
pub(crate) const MAX: usize = 1 << 20;
const BLOCK: usize = 8192;

#[derive(Default)]
pub(super) enum Branch {
    #[default]
    Empty,
    Fork(Box<[Branch; 2]>),
    Block(Box<Snapshot>),
}

pub(super) struct Snapshot {
    depth: usize,
    start: u32,
    base: u32,
    input: Box<[u32]>,
    order: Box<[u32]>,
    root: BvhNode,
    children: Box<[BvhNode]>,
    reused: bool,
}

/// One video owns the scene. The triangle array moves from one CPU
/// tree to the next. Source ids stay in object order while slots move
/// with the builder's permutation. No second packed scene is retained.
#[derive(Default)]
pub(crate) struct Motion {
    ids: Vec<String>,
    materials: Vec<Material>,
    ranges: Vec<std::ops::Range<usize>>,
    source: Vec<BuildPrim>,
    slots: Vec<u32>,
    plan: Branch,
}

pub(crate) type Geometry = (CpuBvh, Vec<Material>, Vec<String>);

impl Motion {
    pub(crate) fn prepare(
        &mut self,
        scene: &Scene,
        frame: &EvaluatedFrame,
        prior: Option<(EvaluatedFrame, CpuBvh)>,
    ) -> Geometry {
        if let Some((previous, cpu)) = prior {
            let mut tree = cpu.into_tree();
            if !self.source.is_empty() && self.update(scene, frame, &previous, &mut tree.tris) {
                self.partition(&mut tree);
                return (tree.into(), self.materials.clone(), self.ids.clone());
            }
        }
        // Face counts can change under scaling and skinning. Throw away
        // every mapping before rebuilding from the full scene.
        *self = Self::default();
        let (raw, materials, ids) = render_tris(scene, frame);
        if crate::renderer_core_enabled() || !(MIN..=MAX).contains(&raw.len()) {
            return (Bvh::build_still(raw), materials, ids);
        }
        self.ids.clone_from(&ids);
        self.materials.clone_from(&materials);
        self.ranges = (0..ids.len() as u32)
            .map(|i| raw.partition_point(|t| t.obj_idx < i)..raw.partition_point(|t| t.obj_idx <= i))
            .collect();
        self.source = raw.iter().enumerate().map(BuildPrim::new).collect();
        self.slots = (0..raw.len() as u32).collect();
        let mut tree = Bvh {
            nodes: Vec::new(),
            tris: raw,
        };
        self.partition(&mut tree);
        (tree.into(), materials, ids)
    }

    fn update(
        &mut self,
        scene: &Scene,
        frame: &EvaluatedFrame,
        previous: &EvaluatedFrame,
        tris: &mut [PackedTri],
    ) -> bool {
        if previous.bone_world != frame.bone_world || self.slots.len() != tris.len() {
            return false;
        }
        let mut changed = vec![false; tris.len()];
        let mut moved = 0;
        for (i, id) in self.ids.iter().enumerate() {
            if previous.object_world.get(id) == frame.object_world.get(id) {
                continue;
            }
            let range = self.ranges[i].clone();
            moved += range.len();
            if range.is_empty() || moved > tris.len() / 4 {
                return false;
            }
            let mat = tris[self.slots[range.start] as usize].mat_idx;
            let faces = flatten_single_object(scene, frame, id, mat, i as u32, None);
            if faces.len() != range.len() {
                return false;
            }
            changed[range.clone()].fill(true);
            for (at, t) in range.zip(faces) {
                tris[self.slots[at] as usize] = t;
                self.source[at] = BuildPrim::new((at, &t));
            }
        }
        self.plan.invalidate(&changed);
        true
    }

    fn partition(&mut self, tree: &mut Bvh) {
        let n = self.source.len();
        let threshold = if rayon::current_num_threads() == 1 {
            usize::MAX
        } else {
            n / 64 + 1024
        };
        let mut prims = self.source.clone();
        Bvh::partition::<false>(&mut prims, &mut tree.nodes, threshold, Some(&mut self.plan));
        // The builder returns a permutation. Each slot is read exactly
        // once, so it can be replaced by its new value immediately.
        let mut from = Vec::with_capacity(n);
        for (output, p) in prims.iter().enumerate() {
            from.push(std::mem::replace(&mut self.slots[p.tri_idx as usize], output as u32));
        }
        reorder_in_place(&mut tree.tris, &mut from);
        if neoblender_ir::envvar::var_os("DEBUG").is_some() {
            eprintln!(
                "nb: reused CPU movie subtrees covering {} of {n} triangles",
                self.plan.reused()
            );
        }
    }
}

impl Branch {
    // An untouched source index still refers to exactly the same primitive
    // in Motion::source. Drop every block containing a changed index, even
    // if it will end up in a different block. We can now compare only IDs
    // instead of retaining nine more floats per input triangle.
    fn invalidate(&mut self, changed: &[bool]) {
        match self {
            Self::Fork(pair) => {
                for child in pair.iter_mut() {
                    child.invalidate(changed);
                }
            }
            Self::Block(s) if s.input.iter().any(|&i| changed[i as usize]) => *self = Self::Empty,
            _ => {}
        }
    }

    fn reused(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Fork(children) => children.iter().map(Self::reused).sum(),
            Self::Block(s) => {
                if s.reused {
                    s.input.len()
                } else {
                    0
                }
            }
        }
    }

    pub(super) fn split(&mut self) -> (&mut Branch, &mut Branch) {
        if !matches!(self, Self::Fork(_)) {
            *self = Self::Fork(Box::default());
        }
        let Self::Fork(children) = self else { unreachable!() };
        let [a, b] = children.as_mut();
        (a, b)
    }

    pub(super) fn fits(count: usize) -> bool {
        count <= BLOCK
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn block<const CORE: bool>(
        &mut self,
        node: &mut BvhNode,
        start: usize,
        prims: &mut [BuildPrim],
        nodes: &mut [BvhNode],
        base: usize,
        depth: usize,
        threshold: usize,
    ) -> usize {
        if let Self::Block(s) = self {
            if depth == s.depth
                && s.input.len() == prims.len()
                && prims.iter().map(|p| p.tri_idx).eq(s.input.iter().copied())
            {
                // An earlier sibling can grow or shrink even if this
                // block's own ordered input is completely unchanged.
                let n = s.children.len();
                *node = s.root;
                nodes[..n].copy_from_slice(&s.children);
                if s.start != start as u32 || s.base != base as u32 {
                    for child in std::iter::once(node).chain(&mut nodes[..n]) {
                        if child.tri_count == 0 {
                            child.left_or_first = (child.left_or_first - s.base) + base as u32;
                        } else {
                            child.left_or_first = (child.left_or_first - s.start) + start as u32;
                        }
                    }
                }
                // Parents consume only the permutation once a subtree is built.
                for (p, &id) in prims.iter_mut().zip(&s.order) {
                    p.tri_idx = id;
                }
                s.reused = true;
                return n;
            }
        }
        *self = Self::Empty;
        let input = prims.iter().map(|p| p.tri_idx).collect();
        let len = Bvh::subdivide::<CORE>(node, start, prims, nodes, base, depth, threshold, None);
        *self = Self::Block(Box::new(Snapshot {
            depth,
            start: start as u32,
            base: base as u32,
            input,
            order: prims.iter().map(|p| p.tri_idx).collect(),
            root: *node,
            children: nodes[..len].into(),
            reused: false,
        }));
        len
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn soup(n: usize) -> Vec<PackedTri> {
        (0..n)
            .map(|i| PackedTri {
                v0: [(i % 193) as f32, (i / 193) as f32, (i % 17) as f32],
                e1: [0.3, 0., 0.],
                e2: [0., 0.25, 0.],
                obj_idx: i as u32,
                ..Default::default()
            })
            .collect()
    }

    fn check_node(a: BvhNode, b: BvhNode) {
        assert_eq!(a.aabb_min.map(f32::to_bits), b.aabb_min.map(f32::to_bits));
        assert_eq!(a.aabb_max.map(f32::to_bits), b.aabb_max.map(f32::to_bits));
        assert_eq!(a.left_or_first, b.left_or_first);
        assert_eq!(a.tri_count, b.tri_count);
    }

    #[test]
    fn moving_inputs_keep_exact_tree_order_and_fresh_attributes() {
        let mut data = soup(36_864);
        let mut plan = Branch::default();
        let mut size = 0;
        let mut compare = |raw: &[PackedTri], moved: &[usize]| {
            if size != raw.len() {
                size = raw.len();
                plan = Branch::default();
            }
            let mut changed = vec![false; size];
            for &i in moved {
                changed[i] = true;
            }
            plan.invalidate(&changed);
            let mut reference_order = Vec::new();
            let reference = Bvh::build_at_threshold::<false>(raw.to_vec(), Some(&mut reference_order), usize::MAX);
            let mut prims: Vec<_> = raw.iter().enumerate().map(BuildPrim::new).collect();
            let mut nodes = Vec::new();
            Bvh::partition::<false>(&mut prims, &mut nodes, 1024, Some(&mut plan));
            let order: Vec<u32> = prims.iter().map(|p| p.tri_idx).collect();
            let built = Bvh {
                nodes,
                tris: order.iter().map(|i| raw[*i as usize]).collect(),
            };
            assert_eq!(reference_order, order);
            assert!(reference.tris == built.tris);
            assert_eq!(reference.nodes.len(), built.nodes.len());
            for (a, b) in reference.nodes.into_iter().zip(built.nodes) {
                check_node(a, b);
            }
            plan.reused()
        };
        assert_eq!(compare(&data, &[]), 0);
        data[17].uv0[1] = 0.9;
        data[33].mat_idx = 123;
        assert_eq!(compare(&data, &[]), data.len());
        data[210].v0[0] += 0.01;
        let reused = compare(&data, &[210]);
        assert!(reused > 0 && reused < data.len());
        data[210].v0[1] += 180.;
        data[80].v0[0] = -0.;
        data.swap(10, 23);
        compare(&data, &[210, 80, 10, 23]);
        data.truncate(24_543);
        compare(&data, &[]);
        compare(&soup(8192), &[]);
        compare(&soup(36_864), &[]);
    }

    #[test]
    fn sparse_scene_matches_full_rebuild_after_degeneracy_motion_and_skin_change() {
        use neoblender_ir::{Mat4, Vec3};
        use neoblender_kernel::evaluate_frame;
        let mut session = neoblender_dsl::SceneSession::new();
        session
            .eval_script(
                r#"
back = sphere(.9,160,120) | mat("gold")
marker = box(.5,.2,.4) | move(-2,0,1) | mat("emissive_cyan",emission_strength=4)
small = sphere(.2,12,8) | move(2,.5,.8) | mat("gold")
timeline(fps=24,frames=12)
anim(marker,0..12,to_pos=(2,0,1),ease="linear")
"#,
                true,
            )
            .unwrap();
        let scene = &session.scene;
        let marker = scene
            .objects
            .keys()
            .find(|id| {
                let mesh = &scene.meshes[&scene.objects[*id].mesh_id];
                mesh.indices.len() == 12
            })
            .unwrap();
        let mut cache = Motion::default();
        let mut prev = None;
        for step in 0..=12 {
            let mut frame = evaluate_frame(scene, step as f64);
            if step == 4 || step == 5 {
                let pose = frame.object_world.get_mut(marker).unwrap();
                *pose = pose.mul(&Mat4::from_scale(if step == 4 {
                    Vec3::new(-1., 1., 0.6)
                } else {
                    Vec3::ZERO
                }));
            }
            if step == 9 {
                frame
                    .bone_world
                    .insert(("rig".into(), "root".into()), (Mat4::IDENTITY, [0.; 3], [1.; 3]));
            }
            let (cpu, materials, ids) = cache.prepare(scene, &frame, prev.take());
            let tree = cpu.tree();
            let (raw, palette, names) = render_tris(scene, &frame);
            let reference = Bvh::build_at_threshold::<false>(raw, None, usize::MAX);
            assert_eq!(ids, names);
            assert_eq!(materials, palette);
            assert!(
                tree.tris == reference.tris,
                "frame {step} has stale geometry or attributes"
            );
            assert_eq!(tree.nodes.len(), reference.nodes.len());
            for (a, b) in reference.nodes.into_iter().zip(&tree.nodes) {
                check_node(a, *b);
            }
            if matches!(step, 0 | 5 | 6 | 9 | 10) {
                assert_eq!(cache.plan.reused(), 0);
            } else if step == 1 && !crate::renderer_core_enabled() {
                assert!(cache.plan.reused() > 0);
            }
            prev = Some((frame, cpu));
        }
    }

    #[test]
    fn cached_descendants_relocate_both_forward_and_back() {
        let data = soup(512);
        let blank = BvhNode {
            aabb_min: [0.; 3],
            aabb_max: [0.; 3],
            left_or_first: 0,
            tri_count: 0,
        };
        let build = |base, start, depth, plan: Option<&mut Branch>| {
            let mut prims: Vec<_> = data.iter().enumerate().map(BuildPrim::new).collect();
            let mut nodes = vec![blank; 2 * data.len()];
            let mut root = blank;
            let n = Bvh::subdivide::<false>(&mut root, start, &mut prims, &mut nodes, base, depth, usize::MAX, plan);
            nodes.truncate(n);
            nodes.push(root);
            nodes
        };
        let mut memo = Branch::default();
        for (base, start, depth, hit) in [
            (17, 19, 3, false),
            (1000, 100, 3, true),
            (1, 0, 3, true),
            (1, 0, 32, false),
        ] {
            let baseline = build(base, start, depth, None);
            let reused = build(base, start, depth, Some(&mut memo));
            assert_eq!(memo.reused() > 0, hit);
            assert_eq!(baseline.len(), reused.len());
            for (a, b) in baseline.into_iter().zip(reused) {
                check_node(a, b);
            }
        }
    }
}
