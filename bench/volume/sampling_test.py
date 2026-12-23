"""Independent numerical checks of the Metal interval samplers, with full-ray quadrature as the oracle."""

import unittest
import numpy as np


class AngularSampling(unittest.TestCase):
    def test_proposals(self):
        rng = np.random.default_rng(7919)
        steps = 4096
        u = (np.arange(steps) + 0.5) / steps
        for typ in ("spot", "panel"):
            checked = 0
            for _ in range(360):
                # Work in the sampling plane. The third component of the axis
                # affects normalization, not the projection on the ray.
                axis = rng.normal(size=3)
                a, b, _ = axis / np.linalg.norm(axis)
                r = rng.uniform(0.1, 3)
                delta = rng.uniform(-1, 3)
                end = rng.uniform(1, 5)
                center = np.arctan2(b, a)
                ang0, ang1 = np.arctan2([-delta, end - delta], r)
                angle = ang0 + (ang1 - ang0) * u
                projected = a * np.cos(angle) + b * np.sin(angle)
                if typ == "spot":
                    cut = rng.uniform(0.5, 0.98)
                    spread = np.arccos(min(1.0, cut / np.hypot(a, b)))
                    visible = projected > cut
                else:
                    cut = 0
                    spread = np.pi / 2
                    visible = projected > 0
                lo = max(ang0, center - spread)
                hi = min(ang1, center + spread)
                if hi <= lo:
                    self.assertFalse(visible.any())
                    continue
                self.assertTrue(np.all((angle[visible] >= lo) & (angle[visible] <= hi)))
                if typ == "spot":
                    th = lo + u * (hi - lo)
                    inv_ang = np.full_like(th, hi - lo)
                else:
                    cdf0, cdf1 = np.sin([lo - center, hi - center])
                    if cdf1 - cdf0 <= 1e-5:
                        continue  # Fallback to legacy distance sampler.
                    v = cdf0 + u * (cdf1 - cdf0)
                    th = center + np.arcsin(v)
                    inv_ang = (cdf1 - cdf0) / np.sqrt(1 - v * v)
                h = r * np.tan(th)
                inv_pdf = inv_ang * (r * r + h * h) / r
                self.assertGreaterEqual(np.min(delta + h), -1e-10)
                self.assertLessEqual(np.max(delta + h), end + 1e-10)
                self.assertTrue(np.all(a * np.cos(th) + b * np.sin(th) >= cut - 1e-10))
                # Independent normalization and a nonconstant test integrand.
                du = (np.arange(steps) + 0.5) / steps
                grid = lo + (hi - lo) * du
                q = np.ones_like(grid) / (hi - lo) if typ == "spot" else np.cos(grid - center) / (cdf1 - cdf0)
                self.assertAlmostEqual((hi - lo) * q.mean(), 1.0, places=6)

                def value(t):
                    return np.maximum(a * np.cos(t) + b * np.sin(t) - cut, 0.0) * np.exp(
                        -0.2 * (delta + r * np.tan(t))
                    )

                estimate = np.mean(value(th) * inv_pdf / (r * r + h * h))
                full = (ang1 - ang0) * np.mean(value(angle)) / r
                self.assertAlmostEqual(estimate, full, delta=2e-5)
                checked += 1
            self.assertGreater(checked, 40)


if __name__ == "__main__":
    unittest.main()
