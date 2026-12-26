//! Session-local details for edits. Keep the serialized summary, including
//! its rounded geometry hash, stable for clients and delivery reports.
use super::{MeshSummary, SceneDiff, SceneSummary};
use crate::{
    AnimTrack, Camera, CaptureDisplay, Constraint, CyclesSettings, Environment, Light, Mat4, Material, RayVisibility,
    RenderSettings, Rig, Scene, SceneObject, Timeline, TriMesh, Units,
};
use std::collections::BTreeMap;
use std::hash::{BuildHasher, Hash, Hasher};
use std::sync::{Arc, OnceLock};

#[derive(Debug)]
struct MeasuredMesh {
    stats: MeshSummary,
    key: u64,
    // Lint is optional. Never walk all faces for area and volume on a
    // summary-only request. Skinned surfaces always bypass this value.
    topology: OnceLock<(crate::TopologyStats, bool)>,
}

#[derive(Clone, Debug, PartialEq)]
struct Surface {
    material: Material,
    images: Vec<Option<u64>>,
}

#[derive(Clone, Debug)]
struct Entry {
    id: String,
    geometry: u64,
    surface: Option<usize>,
}

/// An observation for incremental edits. Compare two captures with
/// [`Self::diff`]. The summary returned by [`Self::capture`] can independently
/// follow a playhead without marking a new edit.
///
/// Mesh attributes and in-memory image pixels use process-local 64-bit
/// fingerprints, never geometry or render cache keys. Native file contents
/// outside the scene aren't watched. Hidden helpers are excluded, but their
/// transforms participate in visible children's world matrices.
#[derive(Clone, Debug, Default)]
pub struct SceneObservation {
    entries: Vec<Entry>,
    geometry: BTreeMap<String, Arc<Geometry>>,
    measured: Arc<BTreeMap<String, Arc<MeasuredMesh>>>,
    surfaces: Vec<Surface>,
    timeline: Timeline,
    tracks: Vec<AnimTrack>,
    rigs: BTreeMap<String, Rig>,
    constraints: Vec<Constraint>,
    cameras: Vec<Camera>,
    lights: Vec<(Light, RayVisibility)>,
    environment: Environment,
    background: Option<u64>,
    units: Units,
    cycles: Option<CyclesSettings>,
    render: RenderSettings,
    display: Option<CaptureDisplay>,
    external_blends: Vec<String>,
}

impl SceneObservation {
    /// Capture the summary and richer edit state in the same pass.
    pub fn capture(scene: &Scene) -> (SceneSummary, Self) {
        Self::collect(scene, None, None)
    }

    /// Capture a subsequent edit. Up to 16 MiB of vertex and index bytes
    /// are retained for exact topology reuse on the following observation.
    pub fn next(&self, scene: &Scene) -> (SceneSummary, Self) {
        Self::collect(scene, (!self.entries.is_empty()).then_some(self), None)
    }

    /// Local, undeformed bounds for the mesh version captured by [`Self::next_tracked`].
    pub fn local_bounds(&self, id: &str) -> Option<crate::Aabb> {
        self.measured.get(id).map(|entry| entry.stats.bounds)
    }

    /// Compute rigid topology lazily, only for the exact mesh version captured by
    /// [`Self::next_tracked`]. The caller must supply that version of the mesh.
    pub fn rigid_topology(&self, id: &str, mesh: &TriMesh) -> Option<(crate::TopologyStats, bool)> {
        let entry = self.measured.get(id)?;
        Some(entry.topology.get_or_init(|| mesh.topology_with_orientation()).clone())
    }

    /// Compute a fresh static summary for a scene with exactly these mesh versions.
    /// A mesh not previously observed is measured directly.
    pub fn tracked_summary(&self, scene: &Scene) -> SceneSummary {
        SceneSummary::collect(
            scene,
            |id, mesh| {
                (
                    self.measured
                        .get(id)
                        .map_or_else(|| MeshSummary::new(mesh), |m| m.stats),
                    (),
                )
            },
            |_, _, _, _| {},
        )
    }

    /// Retain just the measurements for a snapshot. Does not keep materials,
    /// animations or the public scene's byte cache alive.
    pub fn measurements_only(&self) -> Self {
        Self {
            measured: self.measured.clone(),
            ..Self::default()
        }
    }

    /// Observe an editor that records all mesh writes. The predicate must return
    /// true for every mesh whose contents, including shading attributes, may have
    /// changed since this observation. If mutation is not tracked use [`Self::next`].
    /// Retains only small measurements, never a second copy of mesh data.
    pub fn next_tracked(&self, scene: &Scene, changed: impl Fn(&str) -> bool) -> (SceneSummary, Self) {
        Self::collect(scene, Some(self), Some(&changed))
    }

    fn collect(scene: &Scene, previous: Option<&Self>, changed: Option<&dyn Fn(&str) -> bool>) -> (SceneSummary, Self) {
        let mut geometry = BTreeMap::new();
        let mut measured = BTreeMap::new();
        let mut budget = if previous.is_some() && changed.is_none() {
            GEOMETRY_BUDGET
        } else {
            0
        };
        let mut entries = Vec::with_capacity(scene.objects.len());
        let mut surfaces = Vec::new();
        let mut ids = BTreeMap::new();
        let summary = SceneSummary::collect(
            scene,
            |id, mesh| {
                if let Some(dirty) = changed {
                    // A freshly visible mesh may not have been measured yet. Retain
                    // only this observation's working set, even after deletes or hides.
                    let value = previous
                        .and_then(|p| p.measured.get(id))
                        .filter(|_| !dirty(id))
                        .cloned()
                        .unwrap_or_else(|| {
                            let shape = shape_key(
                                bytemuck::cast_slice(&mesh.positions),
                                bytemuck::cast_slice(&mesh.indices),
                            );
                            Arc::new(MeasuredMesh {
                                stats: MeshSummary::new(mesh),
                                key: mesh_key(mesh, shape),
                                topology: OnceLock::new(),
                            })
                        });
                    let fields = (value.stats, value.key);
                    measured.insert(id.to_owned(), value);
                    return fields;
                }
                let prior = previous.and_then(|p| p.geometry.get(id));
                let (stats, shape, saved) = Geometry::measure(mesh, prior, &mut budget);
                if let Some(value) = saved {
                    geometry.insert(id.to_owned(), value);
                }
                (stats, mesh_key(mesh, shape))
            },
            |id, obj, world, mesh| {
                let surface = *ids.entry(&obj.material_id).or_insert_with(|| {
                    let material = scene.materials.get(&obj.material_id)?;
                    let images = material
                        .maps
                        .iter()
                        .flat_map(|m| m.images())
                        .map(|map| scene.images.fingerprint(&map.path))
                        .collect();
                    let index = surfaces.len();
                    surfaces.push(Surface {
                        material: material.clone(),
                        images,
                    });
                    Some(index)
                });
                entries.push(Entry {
                    id: id.to_owned(),
                    geometry: object_key(obj, world, mesh, scene.visibility(id)),
                    surface,
                });
            },
        );
        let details = Self {
            entries,
            geometry,
            measured: Arc::new(measured),
            surfaces,
            timeline: scene.timeline,
            tracks: scene.animations.clone(),
            rigs: scene.rigs.clone(),
            constraints: scene.constraints.clone(),
            cameras: scene.cameras.clone(),
            lights: scene
                .lights
                .iter()
                .map(|l| (l.clone(), scene.visibility(&l.id)))
                .collect(),
            environment: scene.environment.clone(),
            background: scene
                .environment
                .camera_background_map
                .as_ref()
                .and_then(|map| scene.images.fingerprint(&map.path)),
            units: scene.units,
            cycles: scene.cycles,
            render: scene.render_settings,
            display: scene.capture_display.clone(),
            external_blends: scene.external_blends.clone(),
        };
        (summary, details)
    }

    fn objects(&self) -> impl Iterator<Item = (&String, (u64, Option<&Surface>))> {
        self.entries
            .iter()
            .map(|e| (&e.id, (e.geometry, e.surface.map(|i| &self.surfaces[i]))))
    }

    /// Changes since `previous`, in stable object-id order.
    pub fn diff(&self, previous: &Self) -> SceneDiff {
        let mut d = SceneDiff::compare(previous.objects(), self.objects());
        d.anim_changed = self.timeline != previous.timeline
            || self.tracks != previous.tracks
            || self.rigs != previous.rigs
            || self.constraints != previous.constraints;
        d.camera_changed = self.cameras != previous.cameras;
        d.lights_changed = self.lights != previous.lights;
        d.environment_changed = self.environment != previous.environment || self.background != previous.background;
        d.settings_changed = self.render != previous.render
            || self.cycles != previous.cycles
            || self.units != previous.units
            || self.display != previous.display
            || self.external_blends != previous.external_blends;
        d
    }
}

const GEOMETRY_BUDGET: usize = 16 << 20;

struct Geometry {
    positions: Box<[u8]>,
    indices: Box<[u8]>,
    stats: MeshSummary,
    key: u64,
}

impl std::fmt::Debug for Geometry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Geometry")
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

impl Geometry {
    // A public Scene can change in place. Only exact bytes may bypass
    // welding and edge incidence. Even on a hit, the caller still reads
    // the current UVs, normals, crease rule and skin attributes.
    fn measure(
        mesh: &TriMesh,
        previous: Option<&Arc<Self>>,
        budget: &mut usize,
    ) -> (MeshSummary, u64, Option<Arc<Self>>) {
        let positions: &[u8] = bytemuck::cast_slice(&mesh.positions);
        let indices: &[u8] = bytemuck::cast_slice(&mesh.indices);
        let size = positions.len() + indices.len();
        if size < 1024 || size > *budget {
            return (MeshSummary::new(mesh), shape_key(positions, indices), None);
        }
        *budget -= size;
        if let Some(g) = previous.filter(|g| &*g.positions == positions && &*g.indices == indices) {
            return (g.stats, g.key, Some(g.clone()));
        }
        let stats = MeshSummary::new(mesh);
        let key = shape_key(positions, indices);
        let saved = Self {
            positions: positions.into(),
            indices: indices.into(),
            stats,
            key,
        };
        (stats, key, Some(Arc::new(saved)))
    }
}

fn shape_key(positions: &[u8], indices: &[u8]) -> u64 {
    let mut h = foldhash::quality::FixedState::default().build_hasher();
    h.write_usize(positions.len());
    h.write(positions);
    h.write_usize(indices.len());
    h.write(indices);
    h.finish()
}

fn mesh_key(mesh: &TriMesh, shape: u64) -> u64 {
    let mut h = foldhash::quality::FixedState::default().build_hasher();
    h.write_u64(shape);
    // Include full indices and floating-point bit patterns. Prefix lengths
    // so distinct layouts of otherwise identical bytes stay distinguishable.
    for bytes in [
        bytemuck::cast_slice::<_, u8>(&mesh.normals),
        bytemuck::cast_slice(&mesh.uvs),
        bytemuck::cast_slice(&mesh.extra_uvs),
        bytemuck::cast_slice(&mesh.skin_joints),
        bytemuck::cast_slice(&mesh.skin_weights),
    ] {
        h.write_usize(bytes.len());
        h.write(bytes);
    }
    h.write_u64(mesh.smooth_angle_deg.to_bits());
    h.write_u8(mesh.source_normals as u8);
    // Imported procedural materials use local-to-texture transforms even
    // when the vertex positions, UVs and material are unchanged.
    h.write_usize(mesh.texture_spaces.len());
    for space in &mesh.texture_spaces {
        h.write_u8(space.is_some() as u8);
        if let Some(matrix) = space {
            h.write(bytemuck::bytes_of(&matrix.cols));
        }
    }
    h.finish()
}

fn object_key(obj: &SceneObject, world: &Mat4, mesh: u64, visibility: RayVisibility) -> u64 {
    let mut h = foldhash::quality::FixedState::default().build_hasher();
    h.write_u64(mesh);
    obj.mesh_id.hash(&mut h);
    obj.material_id.hash(&mut h);
    obj.parent.hash(&mut h);
    obj.collection.hash(&mut h);
    obj.tags.hash(&mut h);
    obj.rig_attach.as_ref().map(|a| (&a.rig_id, &a.bone_name)).hash(&mut h);
    h.write_u32(visibility.bits());
    h.write(bytemuck::bytes_of(&obj.transform.translation));
    h.write(bytemuck::bytes_of(&obj.transform.rotation_deg));
    h.write(bytemuck::bytes_of(&obj.transform.scale));
    h.write(bytemuck::bytes_of(&world.cols));
    h.finish()
}
