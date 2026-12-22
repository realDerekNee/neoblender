"""facing.py on small made-up shapes (needs numpy, no Blender): python3 interop/web/test_facing.py"""
import unittest

import numpy as np

from facing import behind, drawn_part, patches, viewpoints

QUADS = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]  # a cube, faces outwards
CORNERS = np.array([(x, y, z) for z in (-1, 1) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))], float)


def mesh(quads):
    """The arrays Blender keeps: each corner's edge and vertex, each edge's first vertex, each corner's face."""
    edges, ce, cv, cf = {}, [], [], []
    for f, q in enumerate(quads):
        for k, v in enumerate(q):
            w = q[(k + 1) % len(q)]
            ce.append(edges.setdefault((min(v, w), max(v, w)), len(edges)))
            cv.append(v)
            cf.append(f)
    return ce, cv, np.array([e[0] for e in edges]), cf, len(quads)


def samples(quads, corners):
    p = np.array([corners[list(q)].mean(axis=0) for q in quads])
    n = np.array([np.cross(corners[q[1]] - corners[q[0]], corners[q[2]] - corners[q[1]]) for q in quads])
    return p, n / np.linalg.norm(n, axis=1, keepdims=True)


def cube_hides(p, v):
    """Whether the way from p to v misses the cube, as a ray cast on its faces says."""
    d = np.asarray(v, float) - p
    for t in np.linspace(1e-3, 1, 400):
        if (np.abs(p + d * t) < 1 - 1e-6).all():
            return False
    return True


CAM, RING = viewpoints((6, -6, 4), (-6, 6, -4), (0, 0, 0))


class Patches(unittest.TestCase):
    def test_a_cube_is_one_patch(self):
        self.assertEqual(set(patches(*mesh(QUADS))), {0})

    def test_a_face_wound_the_other_way_is_its_own(self):
        lab = patches(*mesh([*QUADS[:5], QUADS[5][::-1]]))
        self.assertEqual(len(set(lab[:5])), 1)
        self.assertNotEqual(lab[5], lab[0])

    def test_two_cubes(self):
        lab = patches(*mesh(QUADS + [tuple(v + 8 for v in q) for q in QUADS]))
        self.assertEqual([len(set(lab[:6])), len(set(lab[6:])), len(set(lab))], [1, 1, 2])

    def test_a_long_strip(self):
        strip = [(2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2) for k in range(3000)]
        self.assertEqual(set(patches(*mesh(strip))), {0})


class Viewpoints(unittest.TestCase):
    def test_all_round_never_under_the_camera(self):
        self.assertEqual(len(RING), 15)
        self.assertTrue(all(v[2] >= 4 - 1e-6 for v in RING))
        self.assertTrue(all(abs(np.linalg.norm(v) - np.linalg.norm(CAM)) < 1e-6 for v in RING))

    def test_within_the_limit(self):
        _, ring = viewpoints((0, -10, 0), (0, 1, 0), (0, 0, 0), 15)
        self.assertEqual(len(ring), 5)
        for v in ring:
            self.assertLess(np.degrees(np.arccos(-v[1] / 10)), 22)


class Behind(unittest.TestCase):
    def turned(self, quads, clear=cube_hides):
        p, n = samples(quads, CORNERS)
        return behind(p, n, np.zeros(len(quads), int), CAM, RING, clear)

    def test_a_cube_facing_out_stays(self):
        self.assertEqual(self.turned(QUADS), set())

    def test_a_cube_facing_in_is_turned(self):
        self.assertEqual(self.turned([q[::-1] for q in QUADS]), {0})

    def test_a_cap_open_at_the_bottom(self):
        self.assertEqual(self.turned([q[::-1] for q in QUADS[1:]]), {0})
        self.assertEqual(self.turned(QUADS[1:]), set())

    def test_a_room_seen_from_inside_stays(self):
        p, n = samples([q[::-1] for q in QUADS], CORNERS * 20)
        self.assertEqual(behind(p, n, np.zeros(6, int), CAM, RING, lambda a, b: True), set())

    def test_hidden_parts_stay(self):
        self.assertEqual(self.turned([q[::-1] for q in QUADS], clear=lambda p, v: False), set())

    def test_the_films_view_decides_for_a_sheet(self):
        p, n = np.array([[0.0, 0, 0]]), np.array([[-6.0, 6, -4]]) / 88 ** 0.5
        self.assertEqual(behind(p, n, [0], CAM, RING, lambda a, b: True), {0})
        self.assertEqual(behind(p, -n, [0], CAM, RING, lambda a, b: True), set())

    def test_what_the_clip_cuts_away_hides_nothing(self):
        # An eye at the origin looks along y through a wall 1.5 m ahead, its clip plane at 2 m.
        eye, target = (0, 0, 0), (0, 5, 0)
        self.assertAlmostEqual(drawn_part((0, 10, 0), eye, target, 2.0), 8.0)
        # off to the side the clip plane is further along the way: at y = 2, not 2 m from the eye
        p = np.array([5.0, 10.0, 0.0])
        end = p - p / np.linalg.norm(p) * drawn_part(p, eye, target, 2.0)
        self.assertAlmostEqual(end[1], 2.0)
        self.assertLessEqual(drawn_part((0, 1.5, 0), eye, target, 2.0), 0)  # the wall itself
        self.assertLessEqual(drawn_part((0, -3, 0), eye, target, 2.0), 0)  # behind the eye

    def test_a_cupboard_behind_the_wall_a_film_looks_through_is_turned(self):
        eye, target = np.zeros(3), np.array([0.0, 5.0, 0.0])
        door, inwards = np.array([[0.0, 10.0, 0.0]] * 3), np.array([[0.0, 1.0, 0.0]] * 3)

        def clear(near):  # the wall stands 1.5 m ahead of the eye
            def go(p, v):
                far = drawn_part(p, v, target, near) if near else float(np.linalg.norm(p - v))
                return 0 < far <= p[1] - 1.5
            return go

        self.assertEqual(behind(door, inwards, [0, 0, 0], eye, [], clear(0.0)), set())
        self.assertEqual(behind(door, inwards, [0, 0, 0], eye, [], clear(2.0)), {0})


if __name__ == "__main__":
    unittest.main()
