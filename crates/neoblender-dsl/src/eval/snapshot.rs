//! A named snapshot owns its data independently of the live scene. Editors can
//! share each frozen value across snapshots until the transaction log reports
//! a write. Plain SceneSession hosts can mutate public meshes and always copy.
use super::{SceneSession, Value};
use neoblender_ir::{BooleanStack, SceneObservation, TriMesh};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(super) struct Snapshot {
    state: Box<SceneSession>,
    assets: Option<Arc<Assets>>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct Assets {
    pub(super) meshes: BTreeMap<String, Arc<TriMesh>>,
    pub(super) booleans: BTreeMap<String, Arc<BooleanStack>>,
    pub(super) vars: HashMap<String, Arc<Value>>,
}

pub(super) struct Tracking<'a> {
    pub(super) previous: &'a SceneObservation,
    pub(super) versions: &'a mut Option<Arc<Assets>>,
}

impl Assets {
    // Every key left in the active set still matches the live map. Writes
    // evict keys, additions have no frozen version until their first save.
    fn complete(&self, session: &SceneSession) -> bool {
        self.meshes.len() == session.scene.meshes.len()
            && self.booleans.len() == session.scene.editable_booleans.len()
            && self.vars.len() == session.vars.len()
    }

    // After dropping the last snapshot of a value, the active index should
    // not be the only reason a second copy of its buffers stays in memory.
    pub(super) fn prune(&mut self) {
        self.meshes.retain(|_, v| Arc::strong_count(v) > 1);
        self.booleans.retain(|_, v| Arc::strong_count(v) > 1);
        self.vars.retain(|_, v| Arc::strong_count(v) > 1);
    }

    fn freeze(&mut self, session: &SceneSession) {
        for (id, mesh) in &session.scene.meshes {
            self.meshes.entry(id.clone()).or_insert_with(|| Arc::new(mesh.clone()));
        }
        for (id, stack) in &session.scene.editable_booleans {
            self.booleans
                .entry(id.clone())
                .or_insert_with(|| Arc::new(stack.clone()));
        }
        for (id, var) in &session.vars {
            self.vars.entry(id.clone()).or_insert_with(|| Arc::new(var.clone()));
        }
    }

    fn restore(&self, live: &mut SceneSession, dest: &mut SceneSession, current: Option<&Self>) {
        // Comparing version Arcs, not vector pointers, makes buffer reuse
        // independent of allocator address reuse or rounded mesh hashes.
        if current.is_some_and(|c| std::ptr::eq(c, self) && c.complete(live)) {
            dest.scene.meshes = std::mem::take(&mut live.scene.meshes);
            dest.scene.editable_booleans = std::mem::take(&mut live.scene.editable_booleans);
            dest.vars = std::mem::take(&mut live.vars);
            return;
        }
        for (id, mesh) in &self.meshes {
            let same = current
                .and_then(|c| c.meshes.get(id))
                .is_some_and(|v| Arc::ptr_eq(v, mesh));
            let value = if same {
                live.scene.meshes.remove(id).unwrap()
            } else {
                (**mesh).clone()
            };
            dest.scene.meshes.insert(id.clone(), value);
        }
        for (id, stack) in &self.booleans {
            let same = current
                .and_then(|c| c.booleans.get(id))
                .is_some_and(|v| Arc::ptr_eq(v, stack));
            let value = if same {
                live.scene.editable_booleans.remove(id).unwrap()
            } else {
                (**stack).clone()
            };
            dest.scene.editable_booleans.insert(id.clone(), value);
        }
        for (id, var) in &self.vars {
            let same = current
                .and_then(|c| c.vars.get(id))
                .is_some_and(|v| Arc::ptr_eq(v, var));
            let value = if same {
                live.vars.remove(id).unwrap()
            } else {
                (**var).clone()
            };
            dest.vars.insert(id.clone(), value);
        }
    }
}

impl SceneSession {
    /// Release one saved version without changing the live scene or its delta.
    pub fn remove_snapshot(&mut self, name: &str) -> bool {
        self.snapshots.remove(name).is_some()
    }

    /// Save a complete, independently restorable state under this name.
    pub fn snapshot(&mut self, name: &str) {
        let mut state = self.state_copy();
        state.last_observation = Arc::default();
        self.snapshots.insert(
            name.to_owned(),
            Snapshot {
                state: Box::new(state),
                assets: None,
            },
        );
    }

    pub(super) fn snapshot_editor(
        &mut self,
        name: &str,
        current: Option<&SceneObservation>,
        versions: &mut Option<Arc<Assets>>,
    ) {
        let frozen = versions.get_or_insert_with(Arc::default);
        if !frozen.complete(self) {
            Arc::make_mut(frozen).freeze(self);
        }
        let mut state = self.copy_metadata();
        state.last_observation = Arc::new(current.map(SceneObservation::measurements_only).unwrap_or_default());
        self.snapshots.insert(
            name.to_owned(),
            Snapshot {
                state: Box::new(state),
                assets: Some(frozen.clone()),
            },
        );
    }

    /// Restore a named state. The next observation still compares with the
    /// last state seen by the reader.
    pub fn rollback(&mut self, name: &str) -> Result<(), String> {
        self.restore_snapshot(name, &mut None).map(|_| ())
    }

    pub(super) fn restore_snapshot(
        &mut self,
        name: &str,
        versions: &mut Option<Arc<Assets>>,
    ) -> Result<Arc<SceneObservation>, String> {
        let saved = self
            .snapshots
            .get(name)
            .ok_or_else(|| format!("snapshot '{}' not found (available: {:?})", name, self.list_snapshots()))?;
        let mut state = (*saved.state).clone();
        let measurements = state.last_observation.clone();
        let frozen = saved.assets.clone();
        if let Some(assets) = &frozen {
            assets.restore(self, &mut state, versions.as_deref());
        }
        *versions = frozen;
        self.restore_state(state);
        Ok(measurements)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EditorSession;

    #[test]
    fn removed_versions_release_only_unshared_buffers_even_with_a_partial_active_index() {
        let mut e = EditorSession::new();
        e.eval_script("a=cube(1)\nb=sphere(1,16,8)", true).unwrap();
        e.snapshot("old");
        let old = &e.snapshots["old"].assets.as_ref().unwrap().meshes;
        let a1 = Arc::downgrade(&old["mesh_a"]);
        let b = Arc::downgrade(&old["mesh_b"]);
        e.eval_script("a=cube(2)", false).unwrap();
        e.snapshot("new");
        let a2 = Arc::downgrade(&e.snapshots["new"].assets.as_ref().unwrap().meshes["mesh_a"]);
        assert_eq!(b.strong_count(), 2);
        e.eval_script("a=cube(3)", false).unwrap();
        assert!(e.remove_snapshot("new"));
        assert!(a2.upgrade().is_none());
        assert!(a1.upgrade().is_some());
        assert!(b.upgrade().is_some());
        e.snapshot("three");
        e.rollback("old").unwrap();
        assert!(e.remove_snapshot("old"));
        assert!(a1.upgrade().is_none());
        assert!(b.upgrade().is_some());
        assert_eq!(e.summary().objects["a"].size, [1.; 3]);
        e.rollback("three").unwrap();
        assert_eq!(e.summary().objects["a"].size, [3.; 3]);
        assert!(e.remove_snapshot("three"));
        assert!(b.upgrade().is_none());
        assert!(!e.remove_snapshot("three"));
    }
}
