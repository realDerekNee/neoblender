//! Observe long-lived scenes without rereading constant vertex buffers on every edit.
use super::SceneSession;
use neoblender_ir::{EvaluatedFrame, LintReport, MeshPose, SceneDiff, SceneObservation, SceneSummary, TopologyStats};
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

/// A persistent editor with the same editing and validation semantics as [`SceneSession`].
///
/// Changes made through [`Self::eval_script`] use the transaction log to refresh only
/// the affected mesh measurements. Taking a mutable reference to the underlying
/// session (including to its public scene) invalidates all measurements. The next
/// observation then reads every visible mesh before resuming incremental updates.
#[derive(Debug, Clone, Default)]
pub struct EditorSession {
    session: SceneSession,
    // After a rollback the reusable measurements come from the snapshot,
    // while diffs still have to compare against the last observed edit.
    current: Option<Arc<SceneObservation>>,
    versions: Option<Arc<super::snapshot::Assets>>,
}

impl From<SceneSession> for EditorSession {
    fn from(session: SceneSession) -> Self {
        Self {
            session,
            current: None,
            versions: None,
        }
    }
}

impl Deref for EditorSession {
    type Target = SceneSession;

    fn deref(&self) -> &SceneSession {
        &self.session
    }
}

impl DerefMut for EditorSession {
    fn deref_mut(&mut self) -> &mut SceneSession {
        self.current = None;
        self.versions = None;
        &mut self.session
    }
}

impl EditorSession {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn into_inner(self) -> SceneSession {
        self.session
    }

    /// Save a snapshot without invalidating the unchanged scene.
    pub fn snapshot(&mut self, name: &str) {
        self.session
            .snapshot_editor(name, self.current.as_deref(), &mut self.versions);
    }

    /// Reuse the measurements of the restored mesh versions without consuming their delta.
    pub fn rollback(&mut self, name: &str) -> Result<(), String> {
        self.current = Some(self.session.restore_snapshot(name, &mut self.versions)?);
        Ok(())
    }

    /// Release a named version and its unshared buffers. Keep the live scene.
    pub fn remove_snapshot(&mut self, name: &str) -> bool {
        let removed = self.session.remove_snapshot(name);
        if removed {
            if self.session.snapshots.is_empty() {
                self.versions = None;
            } else if let Some(active) = self.versions.as_mut().and_then(Arc::get_mut) {
                active.prune();
            }
        }
        removed
    }

    /// Read the current static summary without consuming the pending delta.
    pub fn summary(&self) -> SceneSummary {
        match &self.current {
            Some(measured) => measured.tracked_summary(&self.scene),
            None => SceneSummary::from_scene(&self.scene),
        }
    }

    /// Evaluate a frame with local bounds for this exact mesh revision.
    pub fn evaluate_frame(&self, frame: f64) -> EvaluatedFrame {
        neoblender_kernel::evaluate_frame_measured(&self.scene, frame, self.current.as_deref())
    }

    /// See [`SceneSession::lint`].
    pub fn lint(&self, check_temporal: bool, aspect: f64) -> LintReport {
        let ev = self.evaluate_frame(self.scene.timeline.start_frame as f64);
        self.lint_at(&ev, check_temporal, aspect)
    }

    /// See [`SceneSession::lint_at`].
    pub fn lint_at(&self, ev: &EvaluatedFrame, check_temporal: bool, aspect: f64) -> LintReport {
        self.session
            .lint_measured(ev, check_temporal, aspect, self.current.as_deref())
    }

    /// The same part topology used in the frame's lint report. Rigid transforms
    /// preserve local topology, but a skin can collapse or stretch faces.
    pub fn part_topology(&self, id: &str, ev: &EvaluatedFrame) -> Option<TopologyStats> {
        let object = self.scene.objects.get(id)?;
        let mesh = self.scene.meshes.get(&object.mesh_id)?;
        let pose = MeshPose::at_frame(&self.scene, ev, object, mesh);
        Some(if pose.skinned() {
            pose.surface().topology_stats()
        } else {
            self.current
                .as_ref()
                .and_then(|m| m.rigid_topology(&object.mesh_id, mesh))
                .map_or_else(|| mesh.topology_stats(), |(stats, _)| stats)
        })
    }

    /// Choose the output ratio for new shots without invalidating cached observations.
    pub fn set_shot_aspect(&mut self, ratio: f64) {
        self.session.set_shot_aspect(ratio);
    }

    /// See [`SceneSession::eval_script`].
    pub fn eval_script(&mut self, src: &str, reset_scene: bool) -> Result<(SceneSummary, SceneDiff), String> {
        self.eval_script_checked(src, reset_scene, |_| Ok(()))
    }

    /// See [`SceneSession::eval_script_checked`].
    pub fn eval_script_checked(
        &mut self,
        src: &str,
        reset_scene: bool,
        check: impl FnOnce(&SceneSession) -> Result<(), String>,
    ) -> Result<(SceneSummary, SceneDiff), String> {
        let previous = self.current.take().unwrap_or_default();
        let cache = if reset_scene {
            &SceneObservation::default()
        } else {
            &*previous
        };
        let mut versions = self.versions.take();
        let tracking = super::snapshot::Tracking {
            previous: cache,
            versions: &mut versions,
        };
        let result = self.session.apply_edit(src, reset_scene, check, Some(tracking));
        self.versions = versions;
        // A rejected edit restores the exact buffers from the last observation.
        self.current = Some(if result.is_ok() {
            self.session.last_observation.clone()
        } else {
            previous
        });
        result
    }

    /// Report scene changes since the last accepted edit or observation.
    pub fn observe_delta(&mut self) -> (SceneSummary, SceneDiff) {
        let previous = self.current.take().unwrap_or_default();
        let result = self.session.observe_edits(Some(&previous));
        self.current = Some(self.session.last_observation.clone());
        result
    }
}
