//! Keep compact local Boolean operands for native .blend editing. Native evaluation and
//! all other exports continue to use the same final mesh even when recording is skipped.
use crate::eval::MeshPart;
use neoblender_ir::{BooleanOperation, BooleanStack, BooleanStep, Mat4, TriMesh, Vec3};
use neoblender_kernel::CsgOp;

// Bound both storage in session snapshots and the number of Blender modifiers to replay.
const MAX_MODIFIERS: usize = 64;
const MAX_FACES: usize = 16_384;

fn supported(mesh: &TriMesh) -> bool {
    !mesh.source_normals
        && mesh.skin_joints.is_empty()
        && mesh.skin_weights.is_empty()
        && mesh.extra_uvs.is_empty()
        && mesh.positions.len() <= MAX_FACES * 2
        && mesh.indices.len() <= MAX_FACES
        && mesh.is_watertight()
}

fn operand(mesh: &TriMesh) -> TriMesh {
    TriMesh {
        positions: mesh.positions.clone(),
        indices: mesh.indices.clone(),
        uvs: mesh.uvs.clone(),
        smooth_angle_deg: mesh.smooth_angle_deg,
        ..TriMesh::default()
    }
}

impl MeshPart {
    pub(crate) fn transform_with_operands(&mut self, m: &Mat4) {
        self.mesh.transform(m);
        if let Some(stack) = self.boolean_stack.as_mut() {
            stack.transform(m);
        }
    }

    /// Return a reference point to track pure translations. Invalidate the recipe on
    /// topology changes, deformation, or any future operation not explicitly supported.
    pub(crate) fn prepare_boolean_step(&mut self, op: &str) -> Option<Vec3> {
        self.boolean_stack.as_ref()?;
        match op {
            "ground" | "on" | "stack" | "align" | "beside" | "move" | "translate" => {
                return self.mesh.positions.first().copied().map(Vec3::from_array);
            }
            "mat" | "material" | "collection" | "tag" | "parent" | "rot" | "rotate" | "scale" | "cut" | "sub"
            | "diff" | "union" | "add" | "intersect" => {}
            _ => self.boolean_stack = None,
        }
        None
    }

    pub(crate) fn record_boolean(&mut self, op: CsgOp, tool: &TriMesh, offsets: &[[f64; 3]]) {
        if offsets.is_empty() {
            return;
        }
        let (n, faces) = self.boolean_stack.as_ref().map_or((0, self.mesh.indices.len()), |s| {
            s.steps.iter().fold((0, s.base.indices.len()), |(n, f), step| {
                (n + step.offsets.len(), f + step.tool.indices.len())
            })
        });
        if self.rig_attach.is_some()
            || !self.parts.is_empty()
            || n + offsets.len() > MAX_MODIFIERS
            || faces + tool.indices.len() > MAX_FACES
            || !supported(tool)
            || (self.boolean_stack.is_none() && !supported(&self.mesh))
        {
            self.boolean_stack = None;
            return;
        }
        let stack = self.boolean_stack.get_or_insert_with(|| {
            Box::new(BooleanStack {
                base: operand(&self.mesh),
                steps: Vec::new(),
            })
        });
        stack.steps.push(BooleanStep {
            operation: match op {
                CsgOp::Difference => BooleanOperation::Difference,
                CsgOp::Union => BooleanOperation::Union,
                CsgOp::Intersect => BooleanOperation::Intersect,
            },
            tool: operand(tool),
            offsets: offsets.into(),
        });
    }
}
