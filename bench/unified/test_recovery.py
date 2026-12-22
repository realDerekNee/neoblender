"""In-memory films and private test locks only. No sealed .blend, Blender or GPU."""
from pathlib import Path
from unittest.mock import patch
import tempfile
import unittest

import engine
import leases
import plan
import quality
import recovery
import reference_cache
import references
import run
import test_r26
import test_resume


class Sealed(unittest.TestCase):
    def setUp(self):
        fx = self.fx = test_r26.Progressive()
        fx.setUp()
        self.addCleanup(fx.doCleanups)
        self.out = fx.root/"scores"
        (self.out/"tickets").mkdir(parents=True)
        self.job = dict(fx.jobs["lone-monk"],id="synthetic",source="project.blend",size_bytes=5)
        self.run_info = dict(revision="a"*40,host=fx.machine)
        self.queue = fx.queue
        self.queue.dir = self.out/"tickets"
        self.queue.track_interruption = True
        for mod in ("raw_pair","reference_cache"):
            mock = patch(mod+".regions",return_value=fx.boxes)
            mock.start()
            self.addCleanup(mock.stop)

    def load(self,source="digest",dest=None):
        dest = dest or self.out
        root = dest/"synthetic/000"
        root.mkdir(parents=True,exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=self.fx.root))
        frame = engine.Frame(self.job,0,root,tmp,self.queue,Path("no-blender"),tmp)
        def worker(t,tag,script,opts,hook=None):
            return self.fx.worker(t,tag,script,dict(frame.cfg,**opts),hook)
        frame.bg = worker
        with patch.object(engine.Frame,"capture",autospec=True) as neo:
            recovery.holdout_reference(frame,dest,self.run_info,source)
            neo.assert_called_once_with(frame)
        return frame

    def test_partial_arm_restored_and_no_cached_timing(self):
        self.fx.fail_at=4
        with self.assertRaisesRegex(RuntimeError,"injected"):
            self.load()
        checkpoint,=(self.out/".holdout-refs").rglob("pending.json")
        prev=plan.data(checkpoint)
        self.assertEqual((len(prev["parts"]),len(prev["history"])),(3,1))
        self.assertFalse(prev["history"][0]["full"]["above_floor"])
        self.assertFalse(list(self.out.rglob("manifest.json")))
        with self.assertRaisesRegex(ValueError,"changed sealed"):
            self.load(source="modified")
        ctx=self.load()
        self.assertEqual(len(self.fx.calls),5)
        self.assertEqual(self.fx.calls[3],self.fx.calls[4])
        self.assertTrue(ctx.psnr["full"]["above_floor"])
        self.assertFalse(checkpoint.exists())
        self.assertEqual(quality.reference_evidence(self.job,0,self.out)[0]["sha256"],ctx.refhash)
        self.assertEqual(leases.budget(self.out,"synthetic")["leases"],0)
        self.assertEqual(len(list(self.out.glob(".holdout-refs/**/interrupted-*/**/lease.json"))),1)
        record=plan.data(self.out/"holdout-progress/synthetic.json")
        self.assertEqual(record["rounds"],2)
        orphan,=(self.out/".holdout-refs").rglob("interruption.json")
        self.assertEqual(plan.data(orphan)["tickets"],["synthetic-000-ref03"])
        self.assertEqual(record["state"],"ready")
        self.assertGreater(record["reference_held_s"],0)
        with self.assertRaisesRegex(ValueError,"unregistered"):
            reference_cache.Entry(self.fx.cache,ctx,self.fx.machine)
        with self.assertRaises(ValueError):
            references.selected(plan.sequence(),["synthetic"])

    def test_five_rounds_hard_stop_keeps_all_ten_raw_blocks(self):
        import numpy as np
        worker=self.fx.worker
        def slow(t,tag,script,opts,hook):
            row=worker(t,tag,script,opts,hook)
            if tag=="cycles":
                n,seed,_=map(int,opts["sweep"].split(":"))
                dest=Path(opts["dest"])/f"{n}-{seed}.rgb"
                i=len(set(self.fx.calls))-1
                self.assertLess(i,12)
                # 5 differences of 4 levels, then 1 difference of -14 levels.
                value=(100,104)[i%2] if i<10 else (114,100)[i%2]
                np.full((8,8,3),(value+i/1000)/255,dtype="<f4").tofile(dest)
                row["rows"][0]["rgb_sha256"]=plan.digest(dest)
                plan.write(t.path/(tag+".json"),row)
            return row
        self.fx.worker=slow
        self.fx.fail_at=11
        with self.assertRaisesRegex(RuntimeError,"injected"):
            self.load()
        info=plan.data(self.out/"holdout-progress/synthetic.json")
        self.assertEqual((info["rounds"],info["last"]["per_arm"]),(5,1280))
        self.assertFalse(info["last"]["full"]["above_floor"])
        frame=self.load()
        self.assertEqual(len(self.fx.calls),13)
        self.assertEqual(len(set(self.fx.calls)),12)
        self.assertTrue(frame.psnr["full"]["above_floor"])
        self.assertEqual(plan.data(self.out/"holdout-progress/synthetic.json")["rounds"],6)

    def test_interrupted_after_publish_uses_same_proof(self):
        a=self.load()
        info=plan.checksum(self.run_info)
        plan.write(self.out/"synthetic/input.json",dict(run=info,job=plan.checksum(self.job)))
        recovery.archive(self.out,"synthetic",info,self.job)
        self.assertFalse(list(self.queue.dir.iterdir()))
        b=self.load()
        self.assertEqual(len(self.fx.calls),4)
        self.assertEqual(a.refhash,b.refhash)
        self.assertTrue((self.out/"synthetic/000/v2.json").exists())

    def test_lease_cap_preserves_pending_and_never_awards(self):
        self.fx.fail_at=3
        with self.assertRaisesRegex(RuntimeError,"injected"):
            self.load()
        with patch.object(recovery,"REFERENCE_SECONDS",5):
            with self.assertRaisesRegex(leases.ReferenceLimit,"参考未收敛，无分"):
                self.load()
        self.assertEqual(len(self.fx.calls),3)
        self.assertFalse(list(self.out.rglob("manifest.json")))
        progress=plan.data(self.out/"holdout-progress/synthetic.json")
        self.assertEqual(progress["rounds"],1)
        self.assertEqual(progress["state"],"pending")
        self.assertFalse(progress["last"]["full"]["above_floor"])

    def test_budget_counts_orphans_and_debits_missing_receipt_once(self):
        root=self.out/"test"
        for name in ("tickets/one","interrupted-1/old","tickets/hard-kill"):
            p=root/name
            p.mkdir(parents=True)
            plan.write(p/"claimed.json",dict(reserved=570))
            if name!="tickets/hard-kill":
                plan.write(p/"lease.json",dict(queued=-1000,take=3,held=250.,valid=name=="tickets/one"))
        budget=recovery.ReferenceBudget(root)
        self.assertEqual(budget.remaining(),4330)
        with patch.object(recovery,"REFERENCE_SECONDS",1080):
            self.queue.reference_budget=budget
            with self.assertRaises(leases.ReferenceLimit):
                with self.queue.take("late") as t:
                    self.assertEqual(t.allowance,10)
                    t.stop=0
                    t.call("late",[],plan.clean_env())
            r=plan.data(self.queue.dir/"late/lease.json")
            self.assertFalse(r["device"] or r["valid"])

    def test_tamper_after_pause_is_not_a_retry(self):
        self.fx.fail_at=2
        with self.assertRaisesRegex(RuntimeError,"injected"):
            self.load()
        f,=self.out.rglob("arm0-*.npy")
        f.write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError,"checkpoint"):
            self.load()
        self.assertEqual(len(self.fx.calls),2)


class Recovery(unittest.TestCase):
    def setUp(self):
        self.case=test_resume.Resume()
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)
        self.out=self.case.root
        self.ticket=self.out/"tickets/phone_dark-000-pair365"
        self.job=self.case.suite["development"][0]
        self.assertEqual(self.job["id"],"phone_dark")

    def test_killed_worker_requeues_entire_scene_and_retains_old_ticket(self):
        stub=run.run_job.side_effect
        def render(job,*args):
            if job==self.job and not self.calls:
                self.calls.append(job["id"])
                self.ticket.mkdir(parents=True)
                (self.ticket/"native.log").write_text("incomplete")
                plan.write(self.out/job["id"]/"partial.json",dict(value=1))
                raise leases.WorkerInterrupted("SIGKILL")
            stub(job,*args)
        self.calls=[]
        run.run_job.side_effect=render
        self.case.execute()
        self.assertEqual(self.calls,self.case.calls[:1])
        self.assertFalse(self.ticket.exists())
        self.assertEqual(len(plan.data(self.out/"SCORES.json")["interrupted"]),1)
        self.assertTrue((self.out/"phone_dark/done.json").is_file())
        self.assertFalse((self.out/"phone_dark/partial.json").exists())
        group,=(self.out/"interrupted/phone_dark").iterdir()
        self.assertFalse(plan.data(group/"interruption.json")["valid"])
        self.assertEqual((group/"tickets"/self.ticket.name/"native.log").read_text(),"incomplete")
        self.assertTrue((group/"scene/partial.json").is_file())
        before=list(self.case.calls)
        self.case.execute()
        self.assertEqual(self.case.calls,before)

    def test_dead_parent_and_partial_ticket_recover_only_bound_scene(self):
        # The mock runner dies with no lease.json; the next run must not overwrite it.
        stub=run.run_job.side_effect
        run.run_job.side_effect=SystemExit(1)
        with self.assertRaises(SystemExit):
            self.case.execute()
        self.ticket.mkdir(parents=True)
        (self.ticket/"native.log").write_text("unfinished")
        run.run_job.side_effect=stub
        self.case.execute()
        self.assertEqual(self.case.calls.count(self.job["id"]),1)
        self.assertEqual(len(list((self.out/"interrupted").rglob("native.log"))),1)

    def test_device_evidence_in_partial_scene_stops_the_entire_run(self):
        run.run_job.side_effect=SystemExit(1)
        with self.assertRaises(SystemExit):
            self.case.execute()
        self.ticket.mkdir(parents=True)
        (self.ticket/"native.log").write_text("GPU Hang")
        with self.assertRaises(leases.StopDevice):
            self.case.execute()
        self.assertTrue((self.out/"STOP.json").is_file())
        self.assertTrue(self.ticket.exists())
        with self.assertRaisesRegex(ValueError,"device stop"):
            self.case.execute()

    def test_unconverged_reference_is_terminal_and_next_scene_runs(self):
        stub=run.run_job.side_effect
        def render(job,*args):
            if job==self.job:
                raise leases.ReferenceLimit()
            stub(job,*args)
        run.run_job.side_effect=render
        self.case.execute()
        row=plan.data(self.out/"SCORES.json")["scenes"][0]
        self.assertIsNone(row["ratio"])
        self.assertEqual(row["reason"],"参考未收敛，无分")
        self.assertGreater(len(self.case.calls),1)
