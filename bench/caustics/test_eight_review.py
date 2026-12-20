"""CPU-only tests for evidence validation, without a queue ticket or device."""
from contextlib import nullcontext, redirect_stdout
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from eight_review import checks, white
import physics_r8 as replay


class ReviewTests(TestCase):
    def test_spatial_and_energy_independent(self):
        rows = [dict(case="a",passed="True",spatial_passed="False"),
                dict(case="b",passed="True",spatial_passed="True")]
        self.assertEqual(checks("p","spatial",rows,"spatial_passed",2)["failed"],"a")
        self.assertEqual(checks("p","energy",rows,"passed",2)["passed"],2)
        with self.assertRaises(AssertionError):
            checks("p","energy",rows[:1],"passed",2)
        with self.assertRaises(AssertionError):
            checks("p","energy",[rows[0],rows[0]],"passed",2)

    def test_duplicate_white_observations_rejected(self):
        log = "test result: ok. 9 passed; 0 failed;\n"
        log += "glass r=0.78 eta=1.5 mu=1 R=0.1 T=0.9\n"*18
        with self.assertRaises(AssertionError):
            white(log)

    def test_capture_wrapper_creates_new_directory_and_isolates_flags(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ticket = object()
            def capture(worker,log,args):
                self.assertIs(ticket,worker)
                self.assertTrue(log.parent.is_dir())
                self.assertNotIn("NB_CAUSTICS_STRAY",os.environ)
                self.assertEqual(os.environ["NB_CAUSTICS_DELTA"],"1")
                return []
            def run_one(*args):
                replay.run.guarded(root/"sub"/"render.log",[replay.build/"gpu_bench","still"],
                                   NB_RENDER_CORE=1,NB_WAVEFRONT=1,NB_CAUSTICS_DELTA=1)
            with patch.object(replay.run,"serial_worker",return_value=nullcontext(ticket)), \
                 patch.object(replay.audit,"render"), patch.object(replay.glass,"neo",side_effect=run_one), \
                 patch.object(replay,"prior",return_value=Path(__file__)), \
                 patch.object(replay.p,"capture",side_effect=capture) as captured, \
                 patch.object(replay.p,"SOURCES",{}),patch.object(replay.p,"BIN",root), \
                 patch.dict(os.environ,{"NB_CAUSTICS_STRAY":"1"},clear=True):
                with redirect_stdout(io.StringIO()):
                    replay.run_qa()
                self.assertEqual(captured.call_count,len(replay.inputs))
                self.assertEqual(os.environ,{"NB_CAUSTICS_STRAY":"1"})
