import copy
import unittest

from scene_profile import CONTROLS, LIMITS, flag, require_effective, require_saved


class SceneProfile(unittest.TestCase):
    def setUp(self):
        self.src = dict(zip(CONTROLS + LIMITS, [5.5, 3, 1.2, 8, 3, 2, 6, 1, 8]))
        self.record = dict(profile='scene', applied_profile='scene', controls=[5.5, 3, 1.2],
                           source_controls=[5.5, 3, 1.2], transport_depth=[8, 3],
                           path_limits=[8, 3, 2, 6, 1, 8])

    def test_every_limit_and_control_matters_on_both_engines(self):
        require_saved(self.src, self.record, self.record)
        for key, values in self.record.items():
            wrong = copy.deepcopy(self.record)
            del wrong[key]
            with self.assertRaises(ValueError):
                require_saved(self.src, wrong, self.record)
            if isinstance(values, list):
                for i in range(len(values)):
                    wrong = copy.deepcopy(self.record)
                    wrong[key][i] += 1
                    with self.assertRaises(ValueError):
                        require_saved(self.src, self.record, wrong)

    def test_shared_override_does_not_count_as_matching(self):
        other = dict(self.record, controls=[0, 0, 0], source_controls=[0, 0, 0])
        with self.assertRaises(ValueError):
            require_saved(self.src, other, other)
        with self.assertRaises(ValueError):
            require_saved(self.src, self.record, dict(self.record, region=[1, 1, 2, 2]))

    def test_metal_requires_effective_receipt(self):
        s = dict(self.src, caustics_reflective=True, caustics_refractive=True,
                 min_light_bounces=0, min_transparent_bounces=0)
        with self.assertRaises(ValueError):
            flag(s)
        s['sample_clamp_direct'] = 0
        line = 'NB_SCENE_EFFECTIVE ' + flag(s)
        require_effective(line, s)
        for x in ('', line + '0', line + '\n' + line + '0'):
            with self.assertRaises(ValueError):
                require_effective(x, s)
