//! Object relationships during one evaluation. The public scene can
//! change between scripts. Never carry these indexes across that boundary.
use super::{SceneSession, PART_TAG};
use neoblender_ir::SceneObject;
use std::collections::{btree_map::Entry, BTreeMap, BTreeSet, HashMap};
use std::sync::OnceLock;

type Objects = BTreeMap<String, SceneObject>;
type Children = HashMap<String, BTreeSet<String>>;

#[derive(Debug, Default)]
pub(super) struct Relations {
    // part_children is also called from read-only geometry queries.
    children: OnceLock<Children>,
    users: Option<HashMap<String, usize>>,
    queried: bool,
}

impl Clone for Relations {
    fn clone(&self) -> Self {
        // A session captured by a validation callback lives independently.
        Self::default()
    }
}

impl Relations {
    fn children(&self, objects: &Objects) -> &Children {
        self.children.get_or_init(|| {
            let mut children = Children::new();
            for (id, obj) in objects {
                if let Some(parent) = &obj.parent {
                    children.entry(parent.clone()).or_default().insert(id.clone());
                }
            }
            children
        })
    }

    fn link(&mut self, id: &str, parent: Option<&str>) {
        if let (Some(map), Some(p)) = (self.children.get_mut(), parent) {
            map.entry(p.to_owned()).or_default().insert(id.to_owned());
        }
    }

    fn unlink(&mut self, id: &str, parent: Option<&str>) {
        if let (Some(map), Some(p)) = (self.children.get_mut(), parent) {
            if let Some(set) = map.get_mut(p) {
                set.remove(id);
                if set.is_empty() {
                    map.remove(p);
                }
            }
        }
    }

    fn add_mesh(&mut self, mesh: &str) {
        if let Some(map) = &mut self.users {
            *map.entry(mesh.to_owned()).or_default() += 1;
        }
    }

    fn drop_mesh(&mut self, mesh: &str) {
        if let Some(map) = &mut self.users {
            let count = map.get_mut(mesh).expect("untracked object mesh");
            *count -= 1;
            if *count == 0 {
                map.remove(mesh);
            }
        }
    }

    // A single replacement should not require an allocation per mesh.
    // Build counts only on the second lookup, then maintain them even
    // for invisible users and changes to just the UV coordinates.
    pub(super) fn shared(&mut self, objects: &Objects, key: &str, except: Option<&str>) -> bool {
        if !self.queried {
            self.queried = true;
            return objects
                .values()
                .any(|o| Some(o.id.as_str()) != except && o.mesh_id == key);
        }
        let users = self.users.get_or_insert_with(|| {
            let mut counts = HashMap::new();
            for o in objects.values() {
                *counts.entry(o.mesh_id.clone()).or_default() += 1;
            }
            counts
        });
        let own = except.and_then(|id| objects.get(id)).is_some_and(|o| o.mesh_id == key);
        users.get(key).copied().unwrap_or(0) > usize::from(own)
    }
}

impl SceneSession {
    /// Only direct tagged children belong to a multi-part asset. Preserve
    /// the object map's key order for mesh reconstruction.
    pub(super) fn part_children(&self, id: &str) -> Vec<String> {
        let objects = &self.scene.objects;
        self.resources
            .relations
            .children(objects)
            .get(id)
            .into_iter()
            .flatten()
            .filter(|key| {
                objects[*key]
                    .tags
                    .iter()
                    .any(|tag| tag.strip_prefix(PART_TAG) == Some(id))
            })
            .cloned()
            .collect()
    }

    pub(super) fn detach_children(&mut self, id: &str) {
        let rel = &mut self.resources.relations;
        // Removal has already looked up the children of each root.
        if let Some(children) = rel.children.get_mut().and_then(|m| m.remove(id)) {
            for child in children {
                self.scene.objects.get_mut(&child).unwrap().parent = None;
            }
        }
    }

    pub(super) fn put_object(&mut self, obj: SceneObject) {
        let rel = &mut self.resources.relations;
        let slot = self.scene.objects.entry(obj.id.clone());
        if let Entry::Occupied(old) = &slot {
            rel.unlink(old.key(), old.get().parent.as_deref());
            rel.drop_mesh(&old.get().mesh_id);
        }
        rel.link(&obj.id, obj.parent.as_deref());
        rel.add_mesh(&obj.mesh_id);
        match slot {
            Entry::Vacant(v) => {
                v.insert(obj);
            }
            Entry::Occupied(mut o) => {
                o.insert(obj);
            }
        }
    }

    pub(super) fn take_object(&mut self, id: &str) -> Option<SceneObject> {
        let obj = self.scene.objects.remove(id)?;
        self.resources.relations.unlink(id, obj.parent.as_deref());
        self.resources.relations.drop_mesh(&obj.mesh_id);
        Some(obj)
    }

    pub(super) fn reparent_object(&mut self, id: &str, parent: String) {
        if let Some(obj) = self.scene.objects.get_mut(id) {
            self.resources.relations.unlink(id, obj.parent.as_deref());
            self.resources.relations.link(id, Some(&parent));
            obj.parent = Some(parent);
            self.unlink_supports(id);
        }
    }

    pub(super) fn change_mesh(&mut self, id: &str, mesh: String) {
        let rel = &mut self.resources.relations;
        let obj = self.scene.objects.get_mut(id).unwrap();
        rel.drop_mesh(&obj.mesh_id);
        rel.add_mesh(&mesh);
        obj.mesh_id = mesh;
    }
}
