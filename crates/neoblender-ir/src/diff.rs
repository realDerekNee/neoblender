use crate::math::Aabb;
use crate::scene::Scene;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObjectSummary {
    pub id: String,
    pub mesh: String,
    pub mat: String,
    pub pos: [f64; 3],
    pub size: [f64; 3],
    pub tris: usize,
    pub wt: bool,
    pub hash: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SceneSummary {
    pub object_count: usize,
    pub unique_meshes: usize,
    pub total_tris: usize,
    pub rig_count: usize,
    pub anim_tracks: usize,
    pub frames: [u32; 2],
    pub fps: f64,
    pub bounds_min: [f64; 3],
    pub bounds_max: [f64; 3],
    pub objects: BTreeMap<String, ObjectSummary>,
}

impl SceneSummary {
    pub fn from_scene(scene: &Scene) -> Self {
        let mut objects = BTreeMap::new();
        let mut total_tris = 0usize;
        let mut scene_box = Aabb::EMPTY;
        // Shared meshes (instances) need topology and content hashing only once per observation.
        let mut mesh_cache = BTreeMap::new();

        for (id, obj) in &scene.objects {
            if !obj.visible {
                continue;
            }
            if let Some(mesh) = scene.meshes.get(&obj.mesh_id) {
                let (local_aabb, triangles, watertight, mesh_hash) =
                    *mesh_cache.entry(&obj.mesh_id).or_insert_with(|| {
                        (
                            mesh.aabb(),
                            mesh.indices.len(),
                            mesh.is_watertight(),
                            mesh.content_hash(),
                        )
                    });
                let world = if obj.parent.is_some() {
                    scene.object_world(id)
                } else {
                    obj.transform.to_mat4()
                };
                let aabb = mesh.transformed_bounds(&world, Some(local_aabb));
                if aabb.is_valid() {
                    scene_box = scene_box.merge(&aabb);
                }
                total_tris += triangles;
                let mut h = mesh_hash;
                for v in obj
                    .transform
                    .translation
                    .iter()
                    .chain(&obj.transform.rotation_deg)
                    .chain(&obj.transform.scale)
                {
                    h ^= (*v * 1e5).round() as i64 as u64;
                    h = h.wrapping_mul(0x100000001b3);
                }
                objects.insert(
                    id.clone(),
                    ObjectSummary {
                        id: id.clone(),
                        mesh: obj.mesh_id.clone(),
                        mat: obj.material_id.clone(),
                        pos: aabb.center().to_array(),
                        size: aabb.size().to_array(),
                        tris: triangles,
                        wt: watertight,
                        hash: h,
                    },
                );
            }
        }

        Self {
            object_count: objects.len(),
            unique_meshes: scene.meshes.len(),
            total_tris,
            rig_count: scene.rigs.len(),
            anim_tracks: scene.animations.len(),
            frames: [scene.timeline.start_frame, scene.timeline.end_frame],
            fps: scene.timeline.fps,
            bounds_min: if scene_box.is_valid() {
                scene_box.min.to_array()
            } else {
                [0.0; 3]
            },
            bounds_max: if scene_box.is_valid() {
                scene_box.max.to_array()
            } else {
                [0.0; 3]
            },
            objects,
        }
    }

    /// Update spatial fields for a requested still. Keep edit identity and
    /// the session's model-based delta independent of the playhead.
    pub fn set_frame_bounds(&mut self, ev: &crate::EvaluatedFrame) {
        for (id, obj) in &mut self.objects {
            if let Some(bb) = ev.object_aabb.get(id) {
                obj.pos = bb.center().to_array();
                obj.size = bb.size().to_array();
            }
        }
        if ev.scene_aabb.is_valid() {
            self.bounds_min = ev.scene_aabb.min.to_array();
            self.bounds_max = ev.scene_aabb.max.to_array();
        }
    }

    pub fn to_compact_text(&self) -> String {
        let mut out = format!(
            "SCENE: objs={} meshes={} tris={} rigs={} tracks={} frames={}..{}@{}fps bounds=({:.2},{:.2},{:.2})..({:.2},{:.2},{:.2})\n",
            self.object_count,
            self.unique_meshes,
            self.total_tris,
            self.rig_count,
            self.anim_tracks,
            self.frames[0],
            self.frames[1],
            self.fps,
            self.bounds_min[0],
            self.bounds_min[1],
            self.bounds_min[2],
            self.bounds_max[0],
            self.bounds_max[1],
            self.bounds_max[2],
        );
        for o in self.objects.values() {
            out.push_str(&format!(
                "  {} [mat={} tris={} wt={}] center=({:.2},{:.2},{:.2}) size=({:.2},{:.2},{:.2})\n",
                o.id,
                o.mat,
                o.tris,
                if o.wt { "ok" } else { "NO" },
                o.pos[0],
                o.pos[1],
                o.pos[2],
                o.size[0],
                o.size[1],
                o.size[2],
            ));
        }
        out
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SceneDiff {
    pub added: Vec<String>,
    pub removed: Vec<String>,
    pub modified: Vec<String>,
    pub unchanged_count: usize,
    pub anim_changed: bool,
}

impl SceneDiff {
    pub fn compute(prev: &SceneSummary, curr: &SceneSummary) -> Self {
        let mut diff = Self::default();
        for (id, o) in &curr.objects {
            match prev.objects.get(id) {
                None => diff.added.push(id.clone()),
                Some(old) if old.hash != o.hash || old.mat != o.mat => diff.modified.push(id.clone()),
                _ => diff.unchanged_count += 1,
            }
        }
        for id in prev.objects.keys() {
            if !curr.objects.contains_key(id) {
                diff.removed.push(id.clone());
            }
        }
        diff.anim_changed = prev.anim_tracks != curr.anim_tracks || prev.frames != curr.frames;
        diff
    }

    pub fn to_compact_text(&self, curr: &SceneSummary) -> String {
        let mut out = format!(
            "DELTA: +{} ~{} -{} (={} unchanged) total_objs={} tris={} frames={}..{}\n",
            self.added.len(),
            self.modified.len(),
            self.removed.len(),
            self.unchanged_count,
            curr.object_count,
            curr.total_tris,
            curr.frames[0],
            curr.frames[1]
        );
        for id in &self.added {
            if let Some(o) = curr.objects.get(id) {
                out.push_str(&format!(
                    "  + {} [mat={} tris={} wt={}] size=({:.2},{:.2},{:.2})\n",
                    id,
                    o.mat,
                    o.tris,
                    if o.wt { "ok" } else { "NO" },
                    o.size[0],
                    o.size[1],
                    o.size[2]
                ));
            }
        }
        for id in &self.modified {
            if let Some(o) = curr.objects.get(id) {
                out.push_str(&format!(
                    "  ~ {} [mat={} tris={} wt={}] center=({:.2},{:.2},{:.2})\n",
                    id,
                    o.mat,
                    o.tris,
                    if o.wt { "ok" } else { "NO" },
                    o.pos[0],
                    o.pos[1],
                    o.pos[2]
                ));
            }
        }
        if !self.removed.is_empty() {
            out.push_str(&format!("  - {:?}\n", self.removed));
        }
        out
    }
}
