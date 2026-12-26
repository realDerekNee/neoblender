"""Synthetic R24 gate tests. No Blender, device, external queue or scene files."""
from contextlib import redirect_stderr
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import plan
import cycles_policy
import quality
import raw_pair
import run
import still_parity
from test_studio import dummy_scene


class R24(unittest.TestCase):
    def test_disk_limits(self):
        args=run.arguments(["suite"])
        self.assertEqual((args.start_free_gib,args.ticket_free_gib),(20,10))
        args=run.arguments(["suite","--start-free-gib","33","--ticket-free-gib","11"])
        self.assertEqual((args.start_free_gib,args.ticket_free_gib),(33,11))
        for opt in (["--ticket-free-gib","0"],["--start-free-gib","8"],["--ticket-free-gib","nan"]):
            with self.assertRaises(SystemExit),redirect_stderr(io.StringIO()):
                run.arguments(["suite",*opt])

    def test_reference_schedule(self):
        targets={"phone_dark":1024,"volume":4096,"perfume_glass":16384,"water":32768}
        for group in plan.sequence().values():
            for job in group:
                parts=plan.samples(job)
                self.assertEqual(sum(k for _,_,_,k in parts),targets.get(job["id"],512))
                for seed in set(s for s,*_ in parts):
                    entries=[e[2:] for e in parts if e[0]==seed]
                    self.assertEqual(sum(k for _,k in entries),job["ref"]//2)
                    self.assertEqual(entries[0][0],0)
                    self.assertTrue(all(a+b==c for (a,b),(c,_) in zip(entries,entries[1:])))
                if len(parts)>2:
                    with self.assertRaises(ValueError):
                        plan.complete([parts[0],*parts[:-1]],job)
                    with self.assertRaises(ValueError):
                        plan.samples(dict(job,ref=512))

    def test_reference_only_subsets(self):
        sc=dummy_scene()
        sc.cycles.samples=2048
        receipt=cycles_policy.configure(sc,True,(1024,1024))
        self.assertTrue(receipt["use_sample_subset"])
        self.assertEqual((sc.cycles.sample_offset,sc.cycles.sample_subset_length),(1024,1024))
        self.assertFalse(receipt["use_denoising"] or receipt["use_adaptive_sampling"])
        for reference,subset in [(False,(0,1024)),(True,(-1,16)),(True,(1025,1024))]:
            with self.assertRaises(ValueError):
                cycles_policy.configure(sc,reference,subset)
        timed=cycles_policy.configure(sc,False)
        self.assertFalse(timed["use_sample_subset"])
        self.assertTrue(timed["use_denoising"] and timed["use_adaptive_sampling"])

    def test_psnr_before_gating(self):
        x=np.zeros((8,8,3),np.uint8)
        self.assertTrue(raw_pair.display_psnr(x,x)["above_floor"])
        good=raw_pair.display_psnr(x,x+2)
        self.assertTrue(good["above_floor"])
        self.assertAlmostEqual(good["db"],42.1102037,6)
        self.assertFalse(raw_pair.display_psnr(x,x+3)["above_floor"])
        row=dict(fresh=True,neo={},cycles={},crops=[dict(neo_dot=1,cycles_dot=1,reference_dot=1,
                 flat_exact=False,neo_sse=0,cycles_sse=0)],max_command_ms=99.999,reference_ok=True)
        with patch("quality.passes",return_value=True):
            self.assertTrue(quality.qualifies(row,False))
            for v in (dict(max_command_ms=100.),dict(reference_ok=False),dict(source_verdict="out-of-noise"),
                      dict(source_verdict="histogram-mismatch")):
                self.assertFalse(quality.qualifies(dict(row,**v),False))

    def test_full_command_spans_and_invalid_evidence(self):
        t=dict(count=3,max_ms=87.,valid=True)
        def log(rows):
            return "".join("NB_METAL_COMMANDS "+json.dumps(d)+"\n" for d in rows)
        self.assertEqual(still_parity.native_max(log([t,dict(t,max_ms=100.),t])),100.)
        for bad in (dict(count=0),dict(valid=False),dict(max_ms=0),dict(max_ms=float("nan"))):
            with self.assertRaises(ValueError):
                still_parity.metal_max([dict(t,**bad)])
        with self.assertRaises(ValueError):
            still_parity.native_max(log([t]*2))

    def test_replay_noise_is_local_and_requires_equal_histograms(self):
        with tempfile.TemporaryDirectory() as d:
            h,w=9,17
            path,other=map(lambda x:Path(d)/x,("a.f32","b.f32"))
            original=np.zeros((h,w,3),np.float32)
            second=original.copy()
            second[-1,-1,0]=.02
            sigma=raw_pair.noise_envelope(original,second)
            self.assertEqual(sigma.shape,(2,3,3))
            self.assertAlmostEqual(sigma[-1,-1,0],.01)
            self.assertEqual(np.count_nonzero(sigma),1)
            key=hashlib.sha256(sigma.astype("<f8").tobytes()).hexdigest()
            def render(f,linear,level=0):
                linear.astype("<f4").tofile(f)
                png=np.zeros_like(original,dtype=np.uint8)
                png[-1,-1,0]=level
                Image.fromarray(png).save(f.with_suffix(".png"))
                route=dict(runtime=0,loaded=["base"]) if f==path else dict(runtime=1,loaded=[],source=[])
                return dict(result=dict(frame=2,w=w,h=h),camera=[{"histogram":[0,3]}]*3,
                            route=route,hot=dict(seed=12),linear=plan.digest(f),png=plan.digest(f.with_suffix(".png")))
            main=render(path,original)
            def verdict(y,x,c,amount,level,expected):
                trace=original.copy()
                trace[y,x,c]=amount
                witness=render(other,trace,level)
                proof=still_parity.pixel_proof(path,other,main,witness,trace.shape,sigma)
                self.assertEqual(still_parity.verdict(main,witness,proof,key),expected)
                with self.assertRaises(ValueError):
                    still_parity.verdict(main,witness,proof,"0"*64)
                witness["camera"][2]={"histogram":[1,2]}
                self.assertEqual(still_parity.verdict(main,witness,proof,key),"histogram-mismatch")
            verdict(-1,-1,0,.009,1,"noise-bounded")
            verdict(-1,-1,0,.011,0,"out-of-noise")
            verdict(-1,-1,0,.001,2,"out-of-noise")
            verdict(-1,-1,1,.001,0,"out-of-noise")
            verdict(0,0,0,.00001,0,"out-of-noise")

    def test_wavefront_shadow_ownership(self):
        # The queue allocator may permute whole path spans. It must never
        # interleave the two rays within one path, even across workgroups.
        text=(plan.ROOT/"crates/neoblender-render/src/metal_pt.metal").read_text()
        kernel=text[text.index("kernel void wf_shadow("):text.index("kernel void wf_shadow_bound(")]
        self.assertNotIn("atomic_add_f32(",text)
        self.assertIn("shadows[tid-1u]",kernel)
        self.assertIn("shadows[tid+1u]",kernel)
        self.assertLess(text.index("shadows[sidx] = sh;"),text.index("shadows[sidx] = sh_vol;"))
        rng=np.random.default_rng(4)
        for _ in range(12):
            groups=rng.integers(0,4,600)
            spans={i:[j for j in (0,1) if g&(1<<j)] for i,g in enumerate(groups)}
            queue=[(i,j) for i in rng.permutation(len(groups)) for j in spans[i]]
            results={}
            for tid in rng.permutation(len(queue)):
                pid=queue[tid][0]
                if tid and queue[tid-1][0]==pid:
                    continue
                pair=tid+1<len(queue) and queue[tid+1][0]==pid
                self.assertNotIn(pid,results)
                results[pid]=[j for _,j in queue[tid:tid+1+int(pair)]]
            self.assertEqual(results,{i:q for i,q in spans.items() if q})
