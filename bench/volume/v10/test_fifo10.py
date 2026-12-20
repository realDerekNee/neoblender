import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json, os
import fifo10 as f


class Tickets(unittest.TestCase):
    def test_ticket_order_and_no_reaping(self):
        with TemporaryDirectory(dir="target") as d:
            p = Path(d)
            a, b, c = [p / f"{i:020d}-10" for i in (1, 2, 3)]
            for t in (a, b, c):
                t.write_text(json.dumps(dict(pid=os.getpid(), waiter=os.getpid())))
            self.assertTrue(f.first(a))
            self.assertFalse(f.first(b))
            with patch.object(f, "live", return_value=False):
                self.assertTrue(f.first(b))
                self.assertTrue(a.is_file())
            a.write_text("{")
            self.assertFalse(f.first(b))
            b.unlink()
            with patch.object(f, "live", return_value=False):
                a.unlink()
                with self.assertRaises(RuntimeError):
                    f.first(b)

    def test_cleanup_exclusive(self):
        with TemporaryDirectory(dir="target") as d:
            p = Path(d)
            queue = p / ".gpu-queue"
            queue.mkdir()
            with patch.object(f.slot.quiet, "LOCK", p / ".gpu-bench.lock"), patch.object(
                f.slot, "base", p
            ), patch.object(f.slot, "stop", p / "stop"), patch.object(
                f.slot.quiet, "competing", return_value=[]
            ):
                with self.assertRaises(ArithmeticError):
                    with f.slot.quiet.prepared_pid() as x, f.fifo(x) as (held, stat):
                        self.assertTrue(f.slot.quiet.owns(held))
                        self.assertEqual(list(queue.iterdir()), [])
                        raise ArithmeticError
                self.assertFalse(f.slot.quiet.LOCK.exists())
                self.assertFalse(list(queue.iterdir()))


if __name__ == "__main__":
    unittest.main()
