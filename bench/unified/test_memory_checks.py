"""Synthetic pressure, complete-pair requeue and separate supplemental reports."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import tempfile
import time
import unittest
from unittest.mock import patch

import host_checks
import leases
import memory_checks as mem
import plan
import run
from test_mobility import MAC, REV, AC, OK


class MemoryTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name).resolve()
        (self.root/".gpu-queue").mkdir()
        self.reg=dict(revision=REV,role="timing",host=MAC,queue_root=str(self.root),fifo="shared-pid")
        self.run=dict(revision=REV,registration=self.reg,mode="primary",host=MAC)
        self.queue=leases.Queue(self.root,registration=self.reg)
        self.job=plan.sequence()["development"][0]
        self.scene=self.job["id"]
        self.seed,self.other=self.job["seeds"][:2]
        self.ctx=SimpleNamespace(label=self.scene+"-000",job=self.job,temp=self.root,cfg={},env={})
        self.calls=[]
        self.samples=[]
        self.readings=[]
        patchers=ExitStack()
        self.addCleanup(patchers.close)
        for p in (patch("leases.competitors",return_value=[]),patch("leases.device_messages",return_value=[]),
                  patch("memory_checks.compilers",return_value=11),
                  patch("memory_checks.usage",return_value=(768,1024)),
                  patch("memory_checks.group",side_effect=lambda pid:{pid}),
                  patch("memory_checks.pressure",return_value=1),
                  patch("memory_checks.snapshot",side_effect=self.snapshot),
                  patch("host_checks.subprocess.check_output",side_effect=[AC,"powermode 0",OK]*60),
                  patch.object(run,"measure",side_effect=self.fake)):
            patchers.enter_context(p)

    def snapshot(self):
        level,count=self.readings.pop(0)
        return dict(at=time.time(),pressure=level,swapouts=count)

    def fake(self,ctx,seed,previous):
        self.calls.append((ctx.temp,seed))
        name=ctx.label+"-pair"+str(seed)
        with self.queue.take(name) as t:
            for n,tag in enumerate(("cycles","native"),start=11):
                self.samples.append(tag)
                t.memory.attach(tag,n)
                t.memory.observe()
                t.meta["commands"].append(dict(log=tag+".log",pid=n,start=time.time(),end=time.time()))
                t.memory.active=None
                t.memory.check()
        return previous

    def issue(self,readings,seed=None):
        self.readings.extend(readings)
        return run.measure_pair(self.ctx,self.seed if seed is None else seed,"history",self.root,self.run)

    def test_swapout_requeues_both_workers_fresh_scratch_and_retains_evidence(self):
        self.assertEqual(self.issue([(1,5),(1,6),(1,6),(1,6)]),"history")
        self.assertEqual(self.samples,["cycles","native"]*2)
        self.assertNotEqual(self.calls[0][0],self.calls[1][0])
        self.assertEqual(self.calls[0][1],self.calls[1][1])
        rows=mem.rejections(self.root,self.scene,plan.checksum(self.run))
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["reason"],"Swapouts increased")
        receipt=plan.data(next(self.queue.dir.glob("*/lease.json")))
        self.assertTrue(receipt["valid"])
        mem.validate(receipt)
        host_checks.check_ticket(receipt,self.reg)
        self.assertEqual(receipt["memory"]["workers"]["native"]["combined"],1035)
        receipt["memory"]["before"]["pressure"]=2
        with self.assertRaises(ValueError):
            mem.validate(receipt)

    def test_two_invalidations_across_seeds_stop_only_this_scene(self):
        self.issue([(1,1),(2,1),(1,1),(1,1)])
        with self.assertRaisesRegex(mem.Insufficient,"内存不够"):
            self.issue([(1,1),(1,2)],self.other)
        self.assertEqual(len(self.calls),3)
        self.assertEqual([r["reason"] for r in mem.rejections(self.root,self.scene,plan.checksum(self.run))],
                         ["memory pressure","Swapouts increased"])
        self.assertFalse((self.root/"STOP.json").exists())
        self.ctx.job=plan.sequence()["development"][1]
        self.ctx.label=self.ctx.job["id"]+"-000"
        self.assertEqual(self.issue([(1,2),(1,2)],self.ctx.job["seeds"][0]),"history")

    def test_mid_ticket_pressure_rejects_even_if_both_endpoints_normal(self):
        with patch("memory_checks.pressure",return_value=2):
            with self.assertRaises(mem.Insufficient):
                self.issue([(1,1)]*4)
        self.assertFalse(self.samples)
        self.assertEqual(len(self.calls),2)

    def test_competing_device_fault_never_requeued(self):
        with patch("leases.device_messages",return_value=["GPU Hang"]):
            with self.assertRaisesRegex(ValueError,"unproven memory"):
                self.issue([(1,8),(1,10)])
        self.assertEqual(len(self.calls),1)
        self.assertFalse((self.root/"rejected-memory").exists())

    def test_unknown_counter_and_limit_are_not_timing_evidence(self):
        with self.assertRaisesRegex(ValueError,"counter reset"):
            self.issue([(1,100),(1,99)])
        self.assertEqual(len(self.calls),1)

    def test_process_and_total_guard_only_spring_cycles_uses_exception(self):
        for scene,tag,a,b in (("spring","cycles",28,30),("spring","post",24,27),
                              ("junk-shop","cycles",24,27),("volume","native",24,27)):
            label=scene+"-000-pair123"
            self.assertEqual(mem.limits(label,tag),(a<<30,b<<30))
            with self.subTest(scene=scene,tag=tag):
                stats=dict(peak=a<<30,combined=b<<30)
                doc=dict(before=dict(pressure=1),non_normal=None,workers={tag:stats})
                self.assertIsNone(mem.reason(label,doc))
                for field in ("peak","combined"):
                    stats[field]+=1
                    self.assertIn("footprint",mem.reason(label,doc))
                    stats[field]-=1

    def test_worker_cap_stops_before_next_process(self):
        with patch("memory_checks.usage",return_value=(1,25<<30)):
            with self.assertRaises(mem.Insufficient):
                self.issue([(1,0)]*4)
        self.assertEqual(self.samples,["cycles","cycles"])

    def test_supplement_only_two_rejections_same_freeze_other_host_no_seconds(self):
        with self.assertRaises(mem.Insufficient):
            self.issue([(1,0),(1,1),(1,1),(1,2)])
        folder=self.root/self.scene
        folder.mkdir()
        plan.write(folder/"failure.json",dict(type="Insufficient",error="内存不够",
                   run=plan.checksum(self.run),job=plan.checksum(self.job)))
        cases=plan.sequence()
        run.publish(self.root,cases,self.run)
        listing=self.root/"MEMORY-ONLY.json"
        other=dict(MAC,model="Mac mini",machine="different")
        self.assertEqual(mem.supplement(listing,cases,REV,other),[self.job])
        self.assertNotIn("cycles_ms",listing.read_text())
        self.assertIn("内存不够",(self.root/"SCORES.md").read_text())
        self.assertIn("36 GiB",(self.root/"SCORES.md").read_text())
        for rev,machine in (("a"*40,other),(REV,MAC),(REV,dict(other,machine="book"))):
            with self.assertRaises(ValueError):
                mem.supplement(listing,cases,rev,machine)
        change=plan.data(listing)["payload"]
        change["jobs"][self.scene]["rejections"].pop()
        plan.write(listing,dict(payload=change,checksum=plan.checksum(change)))
        with self.assertRaises(ValueError):
            mem.supplement(listing,cases,REV,other)
        extra=dict(self.run,mode="supplement",host=other,supplement_jobs=[self.scene],supplement_of="receipt")
        out=self.root/"other"
        out.mkdir()
        run.publish(out,cases,extra)
        doc=plan.data(out/"SCORES.json")
        self.assertFalse(doc["groups"])
        self.assertEqual([r["scene"] for r in doc["scenes"]],[self.scene])
        self.assertIn("独立补测",(out/"SCORES.md").read_text())
        self.assertFalse((out/"MEMORY-ONLY.json").exists())
