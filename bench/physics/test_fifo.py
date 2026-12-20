from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json
import os
import sys

from build import work
from gpu_fifo import first, run, workspace_lock


class FifoTests(TestCase):
    def test_idle_workspace_queue_above_nested_worktree(self):
        with TemporaryDirectory(dir=work) as tmp, patch.dict(os.environ):
            os.environ.pop('NB_BENCH_LOCK', None)
            root = Path(tmp).resolve()
            (root/'.gpu-queue').mkdir()
            src = root/'.worktrees'/'audit'/'bench'/'physics'/'gpu_fifo.py'
            self.assertEqual(workspace_lock(src), root/'.gpu-bench.lock')
            os.environ['NB_BENCH_LOCK'] = str(root/'custom.lock')
            self.assertEqual(workspace_lock(src), root/'custom.lock')

    def test_order_and_ownership(self):
        with TemporaryDirectory(dir=work) as tmp:
            q = Path(tmp)
            a, b = [q/f'{i:020d}-{os.getpid()}' for i in (10,11)]
            for entry in (a,b):
                entry.write_text(json.dumps(dict(pid=os.getpid(),waiter=os.getpid())))
            self.assertTrue(first(q,a))
            self.assertFalse(first(q,b))
            with patch('gpu_fifo.alive', return_value=False):
                self.assertTrue(first(q,b))
            self.assertTrue(a.exists())

    def test_child_sees_lease_and_failure_releases(self):
        with TemporaryDirectory(dir=work) as tmp:
            lock = Path(tmp).resolve()/'fixture.lock'
            with patch.dict(os.environ, NB_BENCH_LOCK=str(lock)):
                status = run([sys.executable, '-c', 'import os,sys; from pathlib import Path; '
                              'sys.exit(7 if int(Path(os.environ["NB_BENCH_LOCK"]).read_text())'
                              ' == os.getppid() else 99)'])
            self.assertEqual(status,7)
            self.assertFalse(lock.exists())
            self.assertFalse(list((lock.parent/'.gpu-queue').iterdir()))

    def test_existing_worker_keeps_its_private_link(self):
        import threading
        with TemporaryDirectory(dir=work) as tmp:
            folder = Path(tmp).resolve()
            other, lock = folder/'owner', folder/'fixture.lock'
            other.write_text('445566\n')
            os.link(other, lock)
            # The previous holder alone removes its own public name.
            def release():
                if lock.samefile(other):
                    lock.unlink()
            thread = threading.Timer(.15, release)
            thread.start()
            try:
                with patch.dict(os.environ, NB_BENCH_LOCK=str(lock)):
                    status = run([sys.executable, '-c', 'pass'])
            finally:
                thread.join()
            self.assertEqual(status, 0)
            self.assertEqual(other.read_text(), '445566\n')
            self.assertFalse(lock.exists())
