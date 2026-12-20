"""CPU-only R7 checks. Never render or join the real GPU queue."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import unittest

from PIL import Image

from glass_seven import check_split, checked_reference, plan, plans, seeds
from round_seven import interval


class TestR7(unittest.TestCase):
    def test_plan_not_selected_on_observed_difference(self):
        self.assertNotIn(42,seeds)
        self.assertEqual(12,len(set(seeds)))
        self.assertRaises(ValueError,interval,[.1]*11,-.034)
        self.assertRaises(ValueError,interval,[.1]*11+[float("nan")],-.034)
        narrow = interval([-.001,.001]*6,-.034)
        self.assertEqual((narrow["mean_ok"],narrow["single_ok"]),(1,0))
        deficit = interval([-.08,-.03]*6,-.034)
        self.assertEqual((deficit["mean_ok"],deficit["single_ok"]),(0,1))
        tied = interval([-.05,.05]*6,-.034)
        self.assertEqual((tied["mean_ok"],tied["single_ok"]),(1,1))

    def test_balanced_disjoint_groups(self):
        seen = {42,117}
        for k in plans:
            rows = plan(k)
            self.assertGreaterEqual(len(rows),4)
            caps = [0,0]
            for _,spp,_,_ in rows:
                caps[int(caps[0]>caps[1])] += spp
            self.assertEqual(caps[0],caps[1])
            self.assertNotIn("filmring03",[row[0] for row in rows])
            self.assertNotIn("filmringr03",[row[0] for row in rows])
            self.assertNotIn("filmringlo0",[row[0] for row in rows])
            stem = k.rstrip("0123456789")
            if k != stem:
                self.assertEqual(rows[:len(plan(stem))],plan(stem))
                self.assertEqual(len(set(r[2] for r in rows)),len(rows))
                continue
            total = 4608 if k in ("paired","ring") else 3072 if k=="band" else 8192
            self.assertEqual(sum(r[1] for r in rows),total)
            for _, n, seed, denoise in rows:
                self.assertLessEqual(n,2048)
                self.assertNotIn(seed,seen)
                self.assertEqual(denoise,k in ("ring","band","paired"))
                seen.add(seed)

    def test_whisky_retains_completed_draws_then_uses_fresh_balanced_pairs(self):
        from glass import cy
        from glass_seven import tile_for
        completed = [(f"filmwhisky{i:02}",256,300007+i*1009,False) for i in range(22)]
        for key in ("whisky","whisky48","whisky64","whisky80"):
            rows = plan(key)
            self.assertEqual(rows[:22],completed)
            self.assertTrue(all(p[1] in (128,384) and tile_for(p[0])==512 for p in rows[22:30]))
            if key!="whisky":
                self.assertEqual(rows[30],("filmbarrel000",128,7100019,False))
            self.assertTrue(all(p[0].startswith("filmcaskcpu") and p[1]==128 and
                                tile_for(p[0])==768 for p in rows[31:]))
            self.assertEqual(len(rows[30:]),2*(plans[key][3]-32))
            self.assertNotIn("filmpeat08",[r[0] for r in rows])
            self.assertEqual(sum(r[1] for r in rows),plans[key][3]*256)
        with TemporaryDirectory() as tmp, patch("glass.base",Path(tmp)), patch("run.guarded") as render:
            self.assertRaises(ValueError,cy,"whisky",1920,"filmwhisky22","256_322205_0x768")
            self.assertRaises(ValueError,cy,"whisky",1920,"filmpeat08","384_6208075_0x512")
            self.assertRaises(ValueError,cy,"whisky",1920,"filmbarrel001","128_7101028_0x384")
            self.assertRaises(ValueError,cy,"whisky",1920,"filmcaskcpu001","128_8101046_0x768")
            render.assert_not_called()

    def test_partial_and_paired_are_disjoint(self):
        from glass import cy
        from glass_seven import split
        self.assertEqual([p[1] for p in plan("paired")], [1536,1536,768,768])
        self.assertEqual(plan("ring")[-1][0],"filmringcpu")
        with TemporaryDirectory() as tmp, patch("glass.base",Path(tmp)), patch("run.guarded") as render:
            for stage in ["filmring03","filmringr03","filmringlo1","filmringquarter0","filmringquarter3","filmringcpu"]:
                self.assertRaises(ValueError,cy,"ring",1920,stage)
            self.assertRaisesRegex(RuntimeError,"Disabled",split,"ring",None)
            render.assert_not_called()

    def test_first_qualified_mean(self):
        d = {"small":{"passed":True},"whisky":{"passed":False}}
        self.assertIsNone(checked_reference(d,"whisky"))
        d.update(whisky64={"passed":True},whisky48={"passed":True})
        self.assertEqual(checked_reference(d,"whisky"),"whisky48")

    def test_no_admission_without_receipts_or_over_40db(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            key = "small"
            rows = plan(key)
            meta = dict(scene="whisky",w=640,h=360,version="test",look="None",exposure=0,threshold=0,denoise=False,
                        seed=0,device="metal",auto_tile=768,offset=0,glossy=0,clamp=0,glossy_bounces=8,
                        max_bounces=12,diffuse_bounces=4,transmission_bounces=12,ms=2,persistent_warmup=False)
            join = dict(meta,stage="joinsmall",sources=[r[0] for r in rows],seeds=[r[2] for r in rows],
                        sum_render_ms=8,spp=8192)
            receipt = folder/"joinsmall.json"
            receipt.write_text(json.dumps(join))
            for suffix,c in [("A",100),("B",101),("",100)]:
                Image.new("RGB",(640,360),(c,c,c)).save(folder/("joinsmall"+suffix+".png"))
            self.assertRaises(FileNotFoundError,check_split,folder,key)
            for name,n,seed,_ in rows:
                (folder/(name+".json")).write_text(json.dumps(dict(meta,stage=name,seed=seed,count=n,spp=n)))
            self.assertTrue(check_split(folder,key)["passed"])
            with patch("glass_seven.db",return_value=40.):
                self.assertFalse(check_split(folder,key)["passed"])
            Image.new("RGB",(640,360),(131,131,131)).save(folder/"joinsmallB.png")
            self.assertFalse(check_split(folder,key)["passed"])
            join["seeds"][0]=join["seeds"][1]
            receipt.write_text(json.dumps(join))
            self.assertRaises(AssertionError,check_split,folder,key)


if __name__ == "__main__":
    unittest.main()
