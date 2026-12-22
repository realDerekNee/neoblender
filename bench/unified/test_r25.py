"""R25 offline failure injection. No processes, GPU, assets or real lock."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import engine
import leases
import plan
import run


class CameraGuards(unittest.TestCase):
    def setUp(self):
        root=tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.out=Path(root.name)

    def test_native_camera_boundary(self):
        cam=engine.volume_camera
        for cap in (32,96,256,1024,4096,8192):
            profile=dict(samples=cap,use_adaptive_sampling=True,adaptive_threshold=.01,
                         adaptive_min_samples=0,film_exposure=1.5)
            pilot=min(80,cap)
            counts=[0]*(cap+1)
            counts[pilot]+=1
            counts[cap]+=1
            receipt=dict(histogram=counts,estimator="cycles_half",exposure=1.5,
                         cap=cap,pilot=pilot,minimum=64,target=.01,step=16)
            self.assertEqual(cam.verify(receipt,2,1,cap,sampling=profile),(pilot+cap)/2)
            for bad in (dict(cap=48),dict(target=.17),dict(minimum=4),dict(step=4),dict(exposure=1.)):
                with self.assertRaises(ValueError):
                    cam.verify({**receipt,**bad},2,1,cap,sampling=profile)

    def test_watchdog_does_not_shrink_or_retry(self):
        ticket=leases.Ticket(self.out,"water-000-pair7")
        ticket.stop=564
        argv=["gpu_bench","still","test.nb",960,540,8192,3,"stage"]
        with patch("leases.time.monotonic",side_effect=[563.,564.]),patch("leases.sp.Popen") as spawn:
            spawn.return_value.poll.side_effect=[None,-15]
            with self.assertRaisesRegex(TimeoutError,"570s.*native"):
                ticket.call("native",argv,dict(plan.FRESH))
        self.assertEqual(ticket.meta["watchdog"],"native")
        self.assertEqual(spawn.call_count,1)
        self.assertEqual(spawn.call_args.args[0][5],"8192")

    def test_failed_tickets_still_report_boundaries(self):
        scene="perfume_glass"
        base=self.out/"tickets"
        label=scene+"-000-pair73"
        ticket=base/label
        ticket.mkdir(parents=True)
        # A command receipt can precede a watchdog interruption in a subsequent frame.
        (ticket/"native.log").write_text('NB_METAL_COMMANDS {"max_ms":100.0,"count":2,"valid":true}\n'
                                         'NB_METAL_COMMANDS {"max_m')
        plan.write(ticket/"lease.json",dict(ticket=label,limit_s=570,held=564.,watchdog="native",
                                            observed_command_ms=leases.observed_peak(ticket)))
        source=base/(label+"-source")
        source.mkdir()
        plan.write(source/"lease.json",dict(ticket=source.name,limit_s=570,held=570.,observed_command_ms=99.99))
        old=base/(scene+"-000-ref00")
        old.mkdir()
        plan.write(old/"lease.json",dict(held=999.))
        (self.out/scene).mkdir()
        plan.write(self.out/scene/"failure.json",dict(error="injected timeout"))
        run.publish(self.out,plan.sequence(),dict(revision="fixture"))
        card=next(x for x in plan.data(self.out/"SCORES.json")["scenes"] if x["scene"]==scene)
        self.assertIsNone(card["ratio"])
        self.assertEqual(card["timed_cap"],4096)
        limits=card["budget"]
        self.assertEqual((limits["leases"],limits["held_s"],limits["metal_ms"]),(2,570.,100.))
        self.assertEqual([x["reason"] for x in limits["violations"]],
                         ["lease watchdog","Metal command >= 100 ms","lease limit"])
        self.assertIn(label,(self.out/"SCORES.md").read_text())

    def test_layered_physical_max(self):
        plan.write(self.out/"post.json",dict(layer_traces={
            k:dict(metal_commands=dict(valid=True,count=4,max_ms=v)) for k,v in [("base",20.),("film",101.)]}))
        self.assertEqual(leases.observed_peak(self.out),101.)
