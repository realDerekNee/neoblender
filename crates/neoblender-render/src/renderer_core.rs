//! Studio shots at large coordinates need conservative bounds to avoid
//! streaks. Choose the policy on the render host, before worker passes.
use neoblender_ir::{Scene, Units};
use std::cell::Cell;
use std::collections::HashSet;
use std::marker::PhantomData;
use std::rc::Rc;

thread_local! {
    static AUTOMATIC: Cell<usize> = const { Cell::new(0) };
}

/// Whether the calling thread should prepare the optional renderer.
/// An explicit NB_RENDER_CORE (or legacy HB_RENDER_CORE) always wins.
pub fn renderer_core_enabled() -> bool {
    match neoblender_ir::envvar::var("RENDER_CORE") {
        Ok(v) => matches!(v.as_str(), "1" | "on" | "true"),
        Err(_) => AUTOMATIC.get() != 0,
    }
}

// Keep the preference on the caller that decides which tree, pipeline
// and denoiser to use. Never mutate process-wide options from a session.
// Non-Send so that drop always restores the counter on this thread.
struct Preference(PhantomData<Rc<()>>);

impl Preference {
    fn enter() -> Self {
        AUTOMATIC.set(AUTOMATIC.get() + 1);
        Self(PhantomData)
    }
}
impl Drop for Preference {
    fn drop(&mut self) {
        AUTOMATIC.set(AUTOMATIC.get() - 1);
    }
}

fn large_shot(scene: &Scene) -> bool {
    if scene.environment.grade.is_none() {
        return false;
    }
    if scene.units != Units::Meters {
        return true;
    }
    // Visit each referenced mesh once, even in an instanced assembly.
    // Walking all objects for every mesh was quadratic on large shots.
    let mut seen = HashSet::new();
    scene.objects.values().filter(|o| o.visible).any(|o| {
        seen.insert(o.mesh_id.as_str())
            && scene.meshes.get(&o.mesh_id).is_some_and(|mesh| {
                let b = mesh.aabb();
                b.is_valid() && b.min.abs().max(b.max.abs()).max_elem() > 20.
            })
    })
}

/// Prefer the optional render core for the lifetime of a large studio
/// shot on the current host thread. Drop the guard before serving a new
/// request. Other threads and child processes keep their own settings.
#[must_use = "keep the guard alive for the render"]
pub fn studio_render_scope(scene: &Scene) -> Option<impl Drop> {
    (neoblender_ir::envvar::var_os("RENDER_CORE").is_none() && large_shot(scene)).then(Preference::enter)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shot() -> Scene {
        let mut s = neoblender_dsl::SceneSession::new();
        s.eval_script(
            r#"body=sphere(.45,24,12)
cam("front",pos=(.9,-3,.2),target=(0,0,0))
shot("hero_dark",subject=body,cam="front",backdrop="none",dof=false)"#,
            true,
        )
        .unwrap();
        s.scene
    }

    #[test]
    fn only_large_graded_scenes_with_visible_meshes_prefer_the_core() {
        let mut s = shot();
        assert!(!large_shot(&s));
        s.units = Units::Centimeters;
        assert!(large_shot(&s));
        let grade = s.environment.grade.take();
        assert!(!large_shot(&s));
        s.environment.grade = grade;
        s.units = Units::Meters;
        let id = s.objects.values().find(|o| o.visible).unwrap().mesh_id.clone();
        s.meshes.get_mut(&id).unwrap().positions[0][1] = -20.;
        assert!(!large_shot(&s));
        s.meshes.get_mut(&id).unwrap().positions[0][1] = -20.01;
        assert!(large_shot(&s));
        for o in s.objects.values_mut() {
            o.visible = false
        }
        assert!(!large_shot(&s));
        s.objects.values_mut().next().unwrap().visible = true;
        s.meshes.clear();
        assert!(!large_shot(&s));
    }

    #[test]
    fn automatic_choice_stays_local_and_survives_nested_scopes_and_early_exit() {
        let before = neoblender_ir::envvar::var_os("RENDER_CORE");
        let initial = renderer_core_enabled();
        let mut s = shot();
        s.units = Units::Millimeters;
        {
            let _guard = studio_render_scope(&s);
            assert_eq!(renderer_core_enabled(), before.is_none() || initial);
            assert_eq!(neoblender_ir::envvar::var_os("RENDER_CORE"), before);
            assert_eq!(std::thread::spawn(renderer_core_enabled).join().unwrap(), initial);
            {
                let _inner = studio_render_scope(&s);
                assert_eq!(AUTOMATIC.get(), if before.is_none() { 2 } else { 0 });
            }
            assert_eq!(AUTOMATIC.get(), if before.is_none() { 1 } else { 0 });
        }
        let result = std::panic::catch_unwind(|| {
            let _guard = studio_render_scope(&s);
            panic!("exercise guard restoration");
        });
        assert!(result.is_err());
        assert_eq!(AUTOMATIC.get(), 0);
        assert_eq!(renderer_core_enabled(), initial);
        assert_eq!(neoblender_ir::envvar::var_os("RENDER_CORE"), before);
        s.units = Units::Meters;
        let _guard = studio_render_scope(&s);
        assert_eq!(renderer_core_enabled(), initial);
    }
}
