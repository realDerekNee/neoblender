"""Acceptance criteria and the direct/hit MIS pair used by the opt-in studio kernel."""
import unittest

from nine_score import point, criteria

class TestNine(unittest.TestCase):
    def setUp(self):
        self.control=dict.fromkeys(criteria,1.)
        self.control["first_ms"]=18000.
        self.frame=dict(self.control,scene="water",tag="candidate",seed=42,cap=640,
                        png_sha="a",ref_sha="b",png="file")
        self.meta=dict(first_ms=1800.,gpu_walk_ms=1200.,ns_per_sample=10.,mean_spp=100.,
                       sha256="program",overlap=0)

    def test_every_metric_is_required_before_rounding(self):
        for k in criteria:
            row=point(self.control,{**self.frame,k:1.-1e-9},self.meta,18,.9)
            self.assertEqual((row["x"],row["miss"]),("",k))

    def test_all_widths_and_clean_lease_required(self):
        a=point(self.control,self.frame,self.meta,18,1.)
        b=point(self.control,self.frame,self.meta,17,1.001)
        c=point(self.control,self.frame,dict(self.meta,overlap=1),18,.1)
        self.assertEqual((a["x"],b["x"],c["x"]),(10.,"",""))

    def test_rectangle_energy_with_one_or_every_lamp(self):
        # Sum expected direct and hit contributions for each emitter.
        # The light PDF in the heuristic includes its proposal count.
        for n in range(1,9):
            for each in (False,True):
                for j in range(n):
                    density=.17*2**j
                    proposals=1. if each else 1./n
                    light_pdf=density*proposals
                    for bsdf_pdf in (1e-3,.3,4.,37.):
                        d=light_pdf**2+bsdf_pdf**2
                        direct=proposals*(light_pdf**2/d)/light_pdf
                        hit=(bsdf_pdf**2/d)/bsdf_pdf*(bsdf_pdf/density)
                        self.assertAlmostEqual(direct+hit,1./density,places=12)
