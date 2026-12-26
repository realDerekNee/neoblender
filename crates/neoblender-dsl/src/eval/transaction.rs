//! Incremental rollback. Scene metadata is copied, but geometry, variables (including
//! hidden prototypes) and editable Boolean operands can dwarf the rest of the session.
//! Route writes to those three maps through this module. Preserve the first value
//! replaced under each key, even across removal and reuse in the same script.
use super::{SceneSession, Value};
use neoblender_ir::{BooleanStack, TriMesh};
use std::collections::{BTreeMap, HashMap};

// Added keys cost only a name and a null pointer. Old buffers move into the log.
type Previous<T> = HashMap<String, Option<Box<T>>>;

#[derive(Debug, Default)]
struct Skin {
    joints: Vec<[u16; 4]>,
    weights: Vec<[f32; 4]>,
}

#[derive(Debug, Default)]
struct Changes {
    meshes: Previous<TriMesh>,
    booleans: Previous<BooleanStack>,
    vars: Previous<Value>,
    // These two operations modify only an attribute on a live mesh. Save just
    // that attribute, and restore it after undoing any subsequent mesh swap.
    uvs: HashMap<String, Vec<[f64; 2]>>,
    skin: HashMap<String, Skin>,
}

#[derive(Debug, Default)]
pub(super) struct EditLog(Option<Box<Changes>>);

impl Clone for EditLog {
    fn clone(&self) -> Self {
        // A copy captured by a validation callback is an independent session.
        Self::default()
    }
}

fn remember<T>(old: &mut Previous<T>, key: &str, value: Option<T>) {
    old.entry(key.to_owned()).or_insert_with(|| value.map(Box::new));
}

fn restore<T>(live: &mut BTreeMap<String, T>, old: Previous<T>) {
    for (key, value) in old {
        if let Some(value) = value {
            live.insert(key, *value);
        } else {
            live.remove(&key);
        }
    }
}

impl SceneSession {
    pub(super) fn begin_edit(&mut self) -> Self {
        let before = self.copy_metadata();
        self.edits.0 = Some(Box::default());
        before
    }

    pub(super) fn copy_metadata(&mut self) -> Self {
        let meshes = std::mem::take(&mut self.scene.meshes);
        let booleans = std::mem::take(&mut self.scene.editable_booleans);
        let vars = std::mem::take(&mut self.vars);
        let before = self.state_copy();
        self.scene.meshes = meshes;
        self.scene.editable_booleans = booleans;
        self.vars = vars;
        before
    }

    pub(super) fn reject_edit(&mut self, mut before: Self) {
        // A reset moved the original session out wholesale. Incremental edits
        // instead left its large maps in the live session.
        if let Some(old) = self.edits.0.take() {
            before.scene.meshes = std::mem::take(&mut self.scene.meshes);
            before.scene.editable_booleans = std::mem::take(&mut self.scene.editable_booleans);
            before.vars = std::mem::take(&mut self.vars);
            restore(&mut before.scene.meshes, old.meshes);
            restore(&mut before.scene.editable_booleans, old.booleans);
            for (key, value) in old.vars {
                if let Some(value) = value {
                    before.vars.insert(key, *value);
                } else {
                    before.vars.remove(&key);
                }
            }
            for (key, uvs) in old.uvs {
                before.scene.meshes.get_mut(&key).unwrap().uvs = uvs;
            }
            for (key, skin) in old.skin {
                let mesh = before.scene.meshes.get_mut(&key).unwrap();
                mesh.skin_joints = skin.joints;
                mesh.skin_weights = skin.weights;
            }
        }
        self.restore_state(before);
    }

    pub(super) fn put_mesh(&mut self, key: String, mesh: TriMesh) {
        if self.scene.meshes.contains_key(&key) {
            self.resources.forget_mesh(&key);
        }
        if let Some(log) = &mut self.edits.0 {
            let old = self.scene.meshes.insert(key.clone(), mesh);
            log.meshes.entry(key).or_insert_with(|| old.map(Box::new));
        } else {
            self.scene.meshes.insert(key, mesh);
        }
    }

    pub(super) fn remove_mesh(&mut self, key: &str) {
        let old = self.scene.meshes.remove(key);
        self.resources.forget_mesh(key);
        if let (Some(log), Some(mesh)) = (&mut self.edits.0, old) {
            remember(&mut log.meshes, key, Some(mesh));
        }
    }

    pub(super) fn put_uvs(&mut self, key: &str, uvs: Vec<[f64; 2]>) {
        self.resources.forget_mesh(key);
        let mesh = self.scene.meshes.get_mut(key).unwrap();
        let old = std::mem::replace(&mut mesh.uvs, uvs);
        if let Some(log) = &mut self.edits.0 {
            if !log.meshes.contains_key(key) {
                log.uvs.entry(key.to_owned()).or_insert(old);
            }
        }
    }

    pub(super) fn put_var(&mut self, id: String, value: Value) {
        if let Some(log) = &mut self.edits.0 {
            let old = self.vars.insert(id.clone(), value);
            log.vars.entry(id).or_insert_with(|| old.map(Box::new));
        } else {
            self.vars.insert(id, value);
        }
    }

    pub(super) fn remove_var(&mut self, id: &str) {
        let old = self.vars.remove(id);
        if let (Some(log), Some(value)) = (&mut self.edits.0, old) {
            remember(&mut log.vars, id, Some(value));
        }
    }

    pub(super) fn put_boolean(&mut self, id: &str, stack: BooleanStack) {
        let old = self.scene.editable_booleans.insert(id.to_owned(), stack);
        if let Some(log) = &mut self.edits.0 {
            remember(&mut log.booleans, id, old);
        }
    }

    pub(super) fn remove_boolean(&mut self, id: &str) {
        let old = self.scene.editable_booleans.remove(id);
        if let (Some(log), Some(stack)) = (&mut self.edits.0, old) {
            remember(&mut log.booleans, id, Some(stack));
        }
    }
}

impl EditLog {
    pub(super) fn invalidate_versions(&self, versions: &mut std::sync::Arc<super::snapshot::Assets>) {
        let Some(log) = &self.0 else { return };
        for id in log.meshes.keys().chain(log.uvs.keys()).chain(log.skin.keys()) {
            if versions.meshes.contains_key(id) {
                std::sync::Arc::make_mut(versions).meshes.remove(id);
            }
        }
        for id in log.booleans.keys() {
            if versions.booleans.contains_key(id) {
                std::sync::Arc::make_mut(versions).booleans.remove(id);
            }
        }
        for id in log.vars.keys() {
            if versions.vars.contains_key(id) {
                std::sync::Arc::make_mut(versions).vars.remove(id);
            }
        }
    }

    pub(super) fn into_mesh_changes(self) -> std::collections::HashSet<String> {
        let Some(log) = self.0 else { return Default::default() };
        log.meshes
            .into_keys()
            .chain(log.uvs.into_keys())
            .chain(log.skin.into_keys())
            .collect()
    }

    /// Called only before computing new weights for a nonempty rig and mesh.
    pub(super) fn before_rebind(&mut self, key: &str, mesh: &mut TriMesh) {
        if let Some(log) = &mut self.0 {
            if !log.meshes.contains_key(key) {
                log.skin.entry(key.to_owned()).or_insert_with(|| Skin {
                    joints: std::mem::take(&mut mesh.skin_joints),
                    weights: std::mem::take(&mut mesh.skin_weights),
                });
            }
        }
    }
}
