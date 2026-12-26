from types import SimpleNamespace
import unittest
import release_policy as policy


class ReleasePolicy(unittest.TestCase):
    def test_depth_must_use_the_connected_layer_cutoff(self):
        depth = policy.PASS_INDEX["Depth"]
        for alpha in (0., 0.5, 1.):
            layer = SimpleNamespace(pass_alpha_threshold=alpha)
            saved = dict(depth_alpha_threshold=alpha, camera_passes=[0, 1, 1, 0])
            policy.verify_depth_source({0, depth}, saved, layer)
            policy.verify_depth_source({0}, {}, layer)
            for passes, spec in (({0}, saved), ({depth}, {}), ({depth}, dict(saved, camera_passes=None)),
                                 ({depth}, dict(saved, depth_alpha_threshold=(alpha + .25) % 1.))):
                with self.assertRaisesRegex(ValueError, "depth cutoff"):
                    policy.verify_depth_source(passes, spec, layer)

    def test_pin_only_the_scenes_comparison_seed(self):
        from types import SimpleNamespace as Item

        def curve(path="cycles.seed", mute=False):
            return Item(data_path=path, mute=mute)

        seed, driver, other, camera, clamp, muted = (
            curve(), curve(), curve(), curve("camera.location"), curve("cycles.sample_clamp_direct"), curve(mute=True))
        bags = {2: Item(fcurves=[seed, camera, muted]), 3: Item(fcurves=[other])}
        action = Item(layers=[Item(strips=[Item(channelbag=bags.get)])])
        scene = Item(animation_data=Item(action=action, action_slot=2, drivers=[driver, clamp]))
        self.assertEqual(policy.pin_timing_seed(scene), 2)
        self.assertTrue(seed.mute and driver.mute and muted.mute)
        self.assertFalse(camera.mute or other.mute or clamp.mute)
        self.assertEqual(policy.pin_timing_seed(scene), 0)
        self.assertEqual(policy.pin_timing_seed(Item(animation_data=None)), 0)

    def test_camera_budget_is_independent_of_identity_and_saved_layer_order(self):
        controls = dict(res=[512, 256], layers=[["main", True, 0], ["second", True, 70]])
        normal = policy.camera_plan(controls)
        other = dict(controls, scene="another", layers=[["detail", True, 70], ["background", True, 0]])
        self.assertEqual(normal, policy.camera_plan(other))
        samples, guides = normal
        self.assertTrue(guides)
        self.assertEqual(policy.layer_samples("USE", samples, 70), 70)
        with self.assertRaises(ValueError):
            policy.camera_plan(dict(controls, layers=[["disabled", False, 0]]))

    def test_layer_budgets(self):
        self.assertEqual(policy.layer_samples("USE", 12, 70), 70)
        self.assertEqual(policy.layer_samples("IGNORE", 12, 70), 12)
        self.assertEqual(policy.layer_samples("BOUNDED", 12, 70), 12)
        self.assertEqual(policy.layer_samples("BOUNDED", 12, 6), 6)
        self.assertEqual(policy.layer_samples("USE", 12, 0), 12)
        with self.assertRaises(ValueError):
            policy.layer_samples("invalid", 12, 70)

    def test_same_path_after_renaming(self):
        for name in ("unknown", "export", "another-2026", "project.123"):
            self.assertEqual(policy.select_backend(name + ".blend"), "instanced")
            self.assertEqual(policy.select_backend(name + ".nb"), "gpu_bench")
            self.assertEqual(policy.select_backend(name + ".nb", sequence=True), "neoblender")
        with self.assertRaises(ValueError):
            policy.select_backend("unknown.blend", sequence=True)

    def test_mixed_features_rejected(self):
        manifest = {key: list(policy.REQUIRED) for key in policy.ARTIFACTS}
        manifest["neoblender"] = []
        policy.require_build(manifest)
        for key in policy.ARTIFACTS:
            with self.assertRaises(ValueError):
                policy.require_build(dict(manifest, **{key: ["bench-linear"]}))

    def test_known_hang_rejected(self):
        flags = dict(NB_RENDER_CORE=0, NB_WAVEFRONT=1)
        policy.validate_product(flags, 1280, 720, 128, 365)
        for bad in (dict(NB_RENDER_CORE=1), dict(NB_CORE_TRACE=1), dict(NB_CORE_NET="joint"), dict(NB_WAVEFRONT=0)):
            with self.assertRaises(ValueError):
                policy.validate_product({**flags, **bad}, 1280, 720, 128, 365)
        with self.assertRaises(ValueError):
            policy.validate_product(dict(flags, NB_RENDER_CORE=1), 1920, 1080, 64, 42)

    def test_exact_guide_flag_follows_renderer_precedence(self):
        base = dict(NB_RENDER_CORE=0, NB_WAVEFRONT=1)
        for key in ("NB_STILL_EXACT_GUIDES", "HB_STILL_EXACT_GUIDES"):
            for value in ("1", 1):
                with self.assertRaisesRegex(ValueError, "guide reuse"):
                    policy.validate_product({**base, key: value}, 1280, 720, 80, 1)
            for value in ("0", 0):
                policy.require_fresh_guides({key: value})
        policy.require_fresh_guides(dict(NB_STILL_EXACT_GUIDES=0, HB_STILL_EXACT_GUIDES=1))

    def test_compositor_from_project(self):
        def tree(names):
            return SimpleNamespace(links=[SimpleNamespace(from_node=SimpleNamespace(type="R_LAYERS"),
                                        from_socket=SimpleNamespace(name=n)) for n in names])
        self.assertEqual(policy.input_passes(tree(["Image", "Emission"])), {0, 1})
        self.assertEqual(policy.input_passes(tree(["Image", "Ambient Occlusion", "Image"])), {0, 2})
        self.assertEqual(policy.input_passes(tree(["Depth", "Mist", "Environment"])), {3, 4, 5})
        self.assertEqual(policy.input_passes(tree(["Emission"])), {1})
        self.assertEqual(policy.input_passes(tree(["Noisy Image", "Alpha"])), {6, 7})
        for bad in (["Image", "Unsupported"], []):
            with self.assertRaises(ValueError):
                policy.input_passes(tree(bad))
        scene = SimpleNamespace(render=SimpleNamespace(use_compositing=True), compositing_node_group=None)
        self.assertFalse(policy.compositor_active(scene))
        scene.compositing_node_group = tree(["Image"])
        self.assertTrue(policy.compositor_active(scene))
        scene.render.use_compositing = False
        self.assertFalse(policy.compositor_active(scene))
