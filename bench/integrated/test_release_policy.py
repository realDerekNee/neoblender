from types import SimpleNamespace
import unittest
import release_policy as policy


class ReleasePolicy(unittest.TestCase):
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
        for bad in (["Image","Depth"], ["Emission"], []):
            with self.assertRaises(ValueError):
                policy.input_passes(tree(bad))
        scene = SimpleNamespace(render=SimpleNamespace(use_compositing=True), compositing_node_group=None)
        self.assertFalse(policy.compositor_active(scene))
        scene.compositing_node_group = tree(["Image"])
        self.assertTrue(policy.compositor_active(scene))
        scene.render.use_compositing = False
        self.assertFalse(policy.compositor_active(scene))
