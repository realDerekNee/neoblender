import unittest

from occupancy import classify, qualify


def event(t, self_ms, other_ms, load=100):
    def client(pid, ms):
        return dict(client_id=pid, creator='process', pid=pid, accumulatedGPUTime=ms*1000000)
    return dict(kind='sample', begin=dict(uptime_ns=t*1000000), end=dict(uptime_ns=t*1000000+1000),
                registry=1, utilization=load, processes=[dict(pid=20, ppid=10)],
                clients=[client(20, self_ms), client(5, other_ms)])


class TestLoad(unittest.TestCase):
    def test_worker_children_do_not_count_against_the_ticket(self):
        stamps = [event(0,0,0,8), event(150,142,1), event(300,285,2)]
        self.assertTrue(qualify(stamps, {10})['quiet'])
        self.assertEqual(classify(stamps, {10}, 50000000, 160000000), '安静时超线')

    def test_competitor_is_counted_without_claiming_preemption(self):
        stamps = [event(0,0,0,8), event(150,55,85), event(300,160,95)]
        self.assertFalse(qualify(stamps, {10})['quiet'])
        self.assertEqual(classify(stamps, {10}, 50000000, 160000000), '被占用')

    def test_incomplete_or_reset_evidence_cannot_pass(self):
        for second in [event(150,100,0), event(900,12,31), dict(kind='gap')]:
            stamps = [event(0,0,30,5),second,event(1000,125,31)]
            self.assertFalse(qualify(stamps, {10})['quiet'])
            self.assertEqual(classify(stamps, {10}, 0, 100000000), '未能归因')
        self.assertFalse(qualify([event(0,0,0,90),event(150,140,1)], {10})['quiet'])
