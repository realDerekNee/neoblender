import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from direct_wall import timed_still


class DirectWallTest(unittest.TestCase):
    def setUp(self):
        self.scene = SimpleNamespace(frame_current=8, cycles=SimpleNamespace(seed=42, samples=32))
        self.bpy = Mock()
        self.handlers = SimpleNamespace(render_init=[], render_complete=[])
        self.bpy.app.handlers = self.handlers
        self.image = Mock()
        self.bpy.data.images = {"Render Result": self.image}

    def run_draw(self):
        self.handlers.render_init[0](self.scene)
        self.handlers.render_complete[0](self.scene)
        return {"FINISHED"}

    def tearDown(self):
        self.assertEqual(self.handlers.render_init, [])
        self.assertEqual(self.handlers.render_complete, [])

    def test_one_draw_then_save(self):
        self.bpy.ops.render.render.side_effect = self.run_draw
        with patch("direct_wall.time.perf_counter", side_effect=[5, 5.25]) as clock:
            self.image.save_render.side_effect = lambda *_a, **_k: self.assertEqual(clock.call_count, 2)
            self.assertEqual(timed_still(self.bpy, self.scene, "shot.png"), 250)
        self.bpy.ops.render.render.assert_called_once_with()
        self.image.save_render.assert_called_once_with("shot.png", scene=self.scene)

    def test_repeated_or_missing_render_is_rejected(self):
        for count in (0, 2):
            def render():
                for _ in range(count):
                    self.run_draw()
                return {"FINISHED"}

            self.bpy.ops.render.render.side_effect = render
            with self.assertRaises(RuntimeError):
                timed_still(self.bpy, self.scene, "shot.png")
        self.image.save_render.assert_not_called()

    def test_reject_changed_seed(self):
        def render():
            self.scene.cycles.seed += 1
            return self.run_draw()

        self.bpy.ops.render.render.side_effect = render
        with self.assertRaises(RuntimeError):
            timed_still(self.bpy, self.scene, None)

    def test_cleanup_on_blender_error(self):
        self.bpy.ops.render.render.side_effect = RuntimeError("cancelled")
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            timed_still(self.bpy, self.scene, None)
