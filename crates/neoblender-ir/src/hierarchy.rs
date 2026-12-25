//! Resolve parent links once, in scene order. A deep chain can run in
//! either lexical direction. Evaluation and delivery use the same links.
use crate::{Mat4, Scene, SceneObject};
use std::collections::{BTreeMap, HashMap};

struct Hierarchy<'a> {
    objects: Vec<(&'a str, &'a SceneObject)>,
    parents: Vec<Option<usize>>,
    order: Vec<usize>,
}

impl<'a> Hierarchy<'a> {
    fn new(scene: &'a Scene) -> Self {
        let objects: Vec<_> = scene.objects.iter().map(|(id, o)| (id.as_str(), o)).collect();
        let indices: HashMap<_, _> = objects.iter().enumerate().map(|(i, &(id, _))| (id, i)).collect();
        let mut parents: Vec<_> = objects
            .iter()
            .map(|(_, o)| o.parent.as_deref().and_then(|p| indices.get(p).copied()))
            .collect();
        let order = parent_order(&mut parents);
        Self {
            objects,
            parents,
            order,
        }
    }
}

// Each walk stops at a root, a completed walk or its own cycle. A raw IR
// graph can contain cycles. Only detach the cycle members, retaining the
// transforms of valid subtrees hanging off those nodes.
fn parent_order(parents: &mut [Option<usize>]) -> Vec<usize> {
    const UNSEEN: usize = usize::MAX;
    const DONE: usize = usize::MAX - 1;
    let mut state = vec![UNSEEN; parents.len()];
    let mut order = Vec::with_capacity(parents.len());
    let mut path = Vec::new();
    for i in 0..parents.len() {
        let mut next = Some(i);
        while let Some(j) = next {
            match state[j] {
                DONE => break,
                UNSEEN => {
                    state[j] = path.len();
                    path.push(j);
                    next = parents[j];
                }
                start => {
                    for &member in &path[start..] {
                        parents[member] = None;
                    }
                    break;
                }
            }
        }
        while let Some(j) = path.pop() {
            state[j] = DONE;
            order.push(j);
        }
    }
    order
}

impl Scene {
    /// Visible objects and their transform ancestors in deterministic scene
    /// order. Each tuple holds an ID, object, and resolved parent ID.
    pub fn visible_hierarchy(&self) -> Vec<(&str, &SceneObject, Option<&str>)> {
        if self.objects.values().all(|o| o.parent.is_none()) {
            return self
                .objects
                .iter()
                .filter(|(_, o)| o.visible)
                .map(|(id, o)| (id.as_str(), o, None))
                .collect();
        }
        let h = Hierarchy::new(self);
        let mut keep: Vec<_> = h.objects.iter().map(|(_, o)| o.visible).collect();
        for &i in h.order.iter().rev() {
            if keep[i] {
                if let Some(p) = h.parents[i] {
                    keep[p] = true;
                }
            }
        }
        h.objects
            .iter()
            .enumerate()
            .filter(|(i, _)| keep[*i])
            .map(|(i, &(id, o))| (id, o, h.parents[i].map(|p| h.objects[p].0)))
            .collect()
    }

    /// Calculate one value for each object, resolving its parent first.
    /// Returned keys retain scene order, independently of traversal order.
    pub fn map_hierarchy<'a, T: Default + Clone>(
        &'a self,
        mut compute: impl FnMut(&'a str, &'a SceneObject, Option<&T>) -> T,
    ) -> BTreeMap<String, T> {
        if self.objects.values().all(|o| o.parent.is_none()) {
            return self
                .objects
                .iter()
                .map(|(id, o)| (id.clone(), compute(id, o, None)))
                .collect();
        }
        let h = Hierarchy::new(self);
        let mut values = vec![T::default(); h.objects.len()];
        for i in h.order {
            let (id, o) = h.objects[i];
            values[i] = compute(id, o, h.parents[i].map(|p| &values[p]));
        }
        h.objects
            .into_iter()
            .zip(values)
            .map(|((id, _), m)| (id.to_owned(), m))
            .collect()
    }

    /// Matrices before animation, constraints or rig attachments.
    pub fn rest_worlds(&self) -> BTreeMap<String, Mat4> {
        self.map_hierarchy::<Mat4>(|_, o, parent| {
            let local = o.transform.to_mat4();
            parent.map_or(local, |p| p.mul(&local))
        })
    }

    /// World transform before animation and constraints, including hidden parents.
    pub fn object_world(&self, id: &str) -> Mat4 {
        let Some(obj) = self.objects.get(id) else {
            return Mat4::IDENTITY;
        };
        if obj.parent.is_none() {
            return obj.transform.to_mat4();
        }
        let mut path = vec![obj];
        let mut parent = obj.parent.as_deref();
        while let Some(key) = parent {
            let Some(obj) = self.objects.get(key) else { break };
            if path.len() == self.objects.len() {
                return self.rest_worlds()[id];
            }
            path.push(obj);
            parent = obj.parent.as_deref();
        }
        let mut iter = path.into_iter().rev();
        let root = iter.next().unwrap().transform.to_mat4();
        iter.fold(root, |m, o| m.mul(&o.transform.to_mat4()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parent_links_are_ordered_once_even_for_cycles_and_reverse_chains() {
        let mut parents = [Some(1), Some(2), Some(3), Some(2), Some(4), Some(1), None, Some(6)];
        let order = parent_order(&mut parents);
        assert_eq!(parents, [Some(1), Some(2), None, None, None, Some(1), None, Some(6)]);
        assert_eq!(order.len(), parents.len());
        let mut seen = [false; 8];
        for id in order {
            assert!(!seen[id]);
            if let Some(parent) = parents[id] {
                assert!(seen[parent]);
            }
            seen[id] = true;
        }
    }
}
