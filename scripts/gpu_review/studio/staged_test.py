from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import staged


class StageTests(unittest.TestCase):
    def test_admission_restarts_after_occupied_sample(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(staged.time, 'sleep'), \
             patch.object(staged.p, 'check_space'):
            quiet = iter([False]*4+[True]+[False]*10)
            ready, values = staged.wait_for_slot(Path(tmp), 10, lambda: 20, quiet.__next__)
            self.assertTrue(ready)
            self.assertEqual(len(values), 11)

    def test_timeout_does_not_request_a_ticket(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(staged.time, 'sleep'), \
             patch.object(staged.time, 'monotonic', side_effect=[0, 0, 1, 2]), \
             patch.object(staged.p, 'check_space'):
            ready, values = staged.wait_for_slot(Path(tmp), 2, lambda: 100, lambda: [])
            self.assertFalse(ready)
            self.assertEqual(len(values), 2)
            self.assertFalse((Path(tmp) / 'tickets').exists())

    def test_stop_claims_attempt_once(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(staged.p, 'check_space'), \
             patch.object(staged.Pair, 'hashes', side_effect=ValueError('changed source')):
            pair = staged.Pair(Path(tmp), 'monster', Path(tmp))
            pair.out.mkdir(parents=True)
            pair.doc['staged_inputs'] = {}
            pair.finish()
            self.assertEqual(pair.doc['status'], 'stopped')
            with self.assertRaisesRegex(ValueError, 'already attempted'):
                pair.finish()
