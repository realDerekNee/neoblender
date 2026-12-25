//! The positions seen by a renderer and by geometric queries at a frame.
use crate::{BoneTransforms, EvaluatedFrame, Mat4, Scene, SceneObject, TriMesh, Vec3};

/// Borrowed mesh and its object transform, with the bone palette resolved
/// once. A rigid bone attachment is already part of the object transform.
#[derive(Debug)]
pub struct MeshPose<'m> {
    mesh: &'m TriMesh,
    world: Mat4,
    deltas: Vec<Mat4>,
}

impl<'m> MeshPose<'m> {
    pub fn rigid(mesh: &'m TriMesh, world: Mat4) -> Self {
        Self {
            mesh,
            world,
            deltas: Vec::new(),
        }
    }

    pub fn at_frame(scene: &Scene, frame: &EvaluatedFrame, obj: &SceneObject, mesh: &'m TriMesh) -> Self {
        let world = frame
            .object_world
            .get(&obj.id)
            .copied()
            .unwrap_or_else(|| obj.transform.to_mat4());
        Self::with_bones(scene, obj, mesh, world, &frame.bone_world)
    }

    /// Also usable while building the frame's world bounds.
    pub fn with_bones(
        scene: &Scene,
        obj: &SceneObject,
        mesh: &'m TriMesh,
        world: Mat4,
        bones: &BoneTransforms,
    ) -> Self {
        let mut pose = Self::rigid(mesh, world);
        let Some(attach) = &obj.rig_attach else { return pose };
        if attach.bone_name.is_some()
            || bones.is_empty()
            || mesh.skin_joints.len() != mesh.positions.len()
            || mesh.skin_weights.len() != mesh.positions.len()
        {
            return pose;
        }
        let Some(rig) = scene.rigs.get(&attach.rig_id) else {
            return pose;
        };
        pose.deltas = rig
            .bones
            .iter()
            .map(|b| {
                bones
                    .get(&(attach.rig_id.clone(), b.name.clone()))
                    .map_or(Mat4::IDENTITY, |entry| entry.0)
            })
            .collect();
        pose
    }

    pub fn source(&self) -> &'m TriMesh {
        self.mesh
    }

    pub fn object_world(&self) -> &Mat4 {
        &self.world
    }

    /// A single-frame mesh with UVs and normals for static export.
    pub fn baked(&self) -> TriMesh {
        if !self.skinned() {
            return self.mesh.transformed(&self.world);
        }
        let mut mesh = self.surface();
        mesh.uvs = self.mesh.uvs.clone();
        mesh.extra_uvs = self.mesh.extra_uvs.clone();
        mesh.compute_normals(mesh.smooth_angle_deg);
        mesh
    }

    pub fn skinned(&self) -> bool {
        !self.deltas.is_empty()
    }

    /// World-space position using the renderer's skin-weight threshold,
    /// normalization and fallback for vertices without valid influences.
    #[inline]
    pub fn position(&self, i: usize) -> Vec3 {
        let p = self.world.transform_point(Vec3::from_array(self.mesh.positions[i]));
        if !self.skinned() {
            return p;
        }
        let mut posed = Vec3::ZERO;
        let mut sum = 0.;
        for (&j, &w) in self.mesh.skin_joints[i].iter().zip(&self.mesh.skin_weights[i]) {
            let w = w as f64;
            if w > 1e-6 {
                if let Some(matrix) = self.deltas.get(j as usize) {
                    posed += matrix.transform_point(p) * w;
                    sum += w;
                }
            }
        }
        if sum > 1e-6 {
            posed / sum
        } else {
            p
        }
    }

    pub fn vertices(&self) -> impl ExactSizeIterator<Item = Vec3> + '_ {
        (0..self.mesh.positions.len()).map(|i| self.position(i))
    }

    /// World-space triangles for spatial queries. Attribute arrays stay
    /// on the source mesh. A mirrored object keeps its outward winding.
    pub fn surface(&self) -> TriMesh {
        let mut indices = self.mesh.indices.clone();
        if self.world.reverses_winding() {
            for tri in &mut indices {
                tri.swap(1, 2);
            }
        }
        TriMesh {
            positions: self.vertices().map(Vec3::to_array).collect(),
            indices,
            smooth_angle_deg: self.mesh.smooth_angle_deg,
            ..TriMesh::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Quat;
    #[test]
    fn rigid_and_derived_normals_preserve_winding_and_singular_fallback() {
        let mesh = TriMesh::new(vec![[1., -2., 3.], [4., 2., 0.], [0., 5., 1.]], vec![[0, 1, 2]]);
        for x in [-3., 0., 2.] {
            let world = Mat4::from_trs(
                Vec3::new(8., -1., 6.),
                Quat::from_euler_xyz_deg([7., 17., 27.]),
                Vec3::new(x, 1., 2.),
            );
            let pose = MeshPose::rigid(&mesh, world);
            let surface = pose.surface();
            let baked = pose.baked();
            assert_eq!(surface.positions, baked.positions);
            assert_eq!(surface.indices, baked.indices);
            assert_eq!(surface.indices[0], if x < 0. { [0, 2, 1] } else { [0, 1, 2] });
            assert!(surface.normals.is_empty() && surface.uvs.is_empty());
            for (src, dst) in mesh.normals.iter().zip(&baked.normals) {
                let n = Vec3::from_array(*src);
                let expected = match world.inverse() {
                    Some(m) => m.transpose().transform_vector(n).normalized(),
                    None => world.transform_vector(n).normalized(),
                };
                assert_eq!(expected.to_array(), *dst);
            }
        }
    }
}
