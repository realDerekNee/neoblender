"""CPU-only coverage of the movie timer and its GPU lease limits."""
from contextlib import contextmanager
import json
import hashlib
from film_display import GRADE
from movie_times import reference_grade
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

import bounded
from cycles_movie import has_overlap, load_records, movie, render_chunk
from movie_times import check_chunks, chosen_median, isolated_median, ratios, same_db, single_trial, traced_spp


class MovieTimer(unittest.TestCase):
    def test_waiting_between_tickets_is_outside_the_cpu_observation_window(self):
        with TemporaryDirectory(dir='.') as d, patch.object(bounded, 'queue'), \
                patch.object(bounded._monitor, 'last', {}) as samples:
            with bounded.lease(Path(d) / 'log', 'first'):
                samples['12'] = (100., 3.45, 100., 3.45)
            self.assertIn('12', samples)
            with bounded.lease(Path(d) / 'log', 'second'):
                self.assertEqual(samples, {})

    def test_listener_check_is_opt_in_and_preserves_encoder_detection(self):
        processes = '1 0 /path/Blender\n2 0 /opt/bin/ffmpeg\n3 9 /own/Blender\n4 3 /own/ffmpeg'
        with patch.dict(os.environ, {}, clear=True), patch('subprocess.check_output', return_value=processes), \
                patch.object(bounded._monitor, 'check', return_value=True) as monitor:
            self.assertEqual(bounded.renderers(9), {('1', 'Blender'), ('2', 'ffmpeg')})
            monitor.assert_not_called()
            os.environ['VIDEO_IDLE_BRIDGE_LOG'] = 'trace'
            self.assertEqual(bounded.renderers(9), {('2', 'ffmpeg')})
            monitor.assert_called_once_with('1', 'trace')

    def test_connected_or_busy_bridge_is_concurrent(self):
        from idle_bridge import IdleBridge
        sock = '/private/tmp/neoblender_blender_daemon.sock'
        ident = (' SN /Blender --background --factory-startup --python '
                 '/repo/neoblender_bridge/worker.py -- --socket ' + sock)
        listening = 'p37\nf4\nn' + sock + '\n'
        with TemporaryDirectory(dir='.') as tmp:
            log = Path(tmp) / 'seen'
            monitor = IdleBridge()
            def check(clock='0:01.23', cpu='0.0', files=listening):
                with patch('subprocess.check_output', side_effect=[clock + ' ' + cpu + ident, files]):
                    return monitor.check('37', log)
            self.assertTrue(check())
            self.assertTrue(check('0:01.24'))
            self.assertFalse(check('0:01.25'))
            self.assertFalse(check('0:01.48'))
            self.assertFalse(check('0:01.48', files=listening+'f7\nnconnected\n'))
            self.assertFalse(check('0:01.48', cpu='0.1'))
            self.assertFalse(check('0:01.48', files=''))
            self.assertEqual(len(log.read_text().splitlines()), 7)
            for reply in ['0:03.25 0.0 S /Blender -b file.blend', OSError('no access')]:
                with patch('subprocess.check_output', side_effect=[reply]):
                    self.assertFalse(monitor.check('37', log))

    def test_one_shared_queue_entry_per_batch_including_exception(self):
        with TemporaryDirectory(dir='.') as d, patch.object(bounded, 'queue') as shared:
            with self.assertRaisesRegex(RuntimeError, 'stop'):
                with bounded.lease(Path(d) / 'log', 'first'):
                    raise RuntimeError('stop')
            with bounded.lease(Path(d) / 'log', 'second'):
                pass
            self.assertEqual([call.args for call in shared.call_args_list], [('first',), ('second',)])
            self.assertEqual(shared.return_value.__enter__.call_count, 2)
            self.assertEqual(shared.return_value.__exit__.call_count, 2)

    def test_provider_is_required_and_owns_both_ends_of_the_ticket(self):
        provider = Mock()
        events = []

        @contextmanager
        def gpu_lock(cmd):
            events.append(('enter', cmd))
            try:
                yield
            finally:
                events.append(('leave', cmd))

        provider.gpu_lock = gpu_lock
        with TemporaryDirectory(dir='.') as d:
            log = Path(d) / 'log'
            with patch.dict(sys.modules, {'gpu_lock': provider}):
                for name in ('trial', 'repeat'):
                    with bounded.lease(log, name):
                        events.append(('work', name))
            self.assertEqual(events, [
                ('enter', 'video-denoise trial'), ('work', 'trial'), ('leave', 'video-denoise trial'),
                ('enter', 'video-denoise repeat'), ('work', 'repeat'), ('leave', 'video-denoise repeat'),
            ])
            with patch.dict(sys.modules, {'gpu_lock': None}):
                with self.assertRaises(ImportError), bounded.lease(log, 'no-provider'):
                    self.fail('must never run outside the shared queue')

    def test_lease_clamps_long_requests(self):
        start = time.monotonic()
        b = bounded.Batch(lambda *args: None, 3600)
        self.assertLessEqual(b.left(), 550)
        self.assertLess(b.limit - start, 600)

    def test_deadline_terminates_child(self):
        log = []
        b = bounded.Batch(lambda *args: log.append(args), 1.25)
        with patch.object(bounded, 'renderers', return_value=set()):
            with self.assertRaises(TimeoutError):
                b.run([sys.executable, '-c', 'import time; time.sleep(20)'], 'timeout')
        self.assertLess(time.monotonic() - b.start, 10)
        self.assertEqual(log[-1][0], 'timeout')
        self.assertLess(log[-1][4], 0)

    def test_incomplete_and_inconsistent_runs(self):
        with TemporaryDirectory(dir='.') as d:
            path = Path(d) / 'fast.jsonl'
            row = dict(frame=0, spp=7, seconds=1., oidn=True, device=['GPU'])
            path.write_text(json.dumps(row))
            self.assertEqual(load_records(path, 'fast'), [row])
            for changes in [dict(frame=2), dict(frame=0), dict(spp=8), dict(oidn=False),
                            dict(device=[]), dict(seconds=0)]:
                other = dict(row, frame=1)
                other.update(changes)
                path.write_text(json.dumps(row) + '\n' + json.dumps(other))
                with self.assertRaises(ValueError):
                    load_records(path, 'fast')

    def test_adaptive_trials_must_use_one_recorded_threshold_and_seed(self):
        row = dict(frame=0, spp=24, seconds=1., oidn=True, device=['GPU'],
                   threshold=.08, min_samples=4, seed=0)
        with TemporaryDirectory(dir='.') as d:
            path = Path(d) / 'fast.jsonl'
            path.write_text(json.dumps(row))
            self.assertEqual(load_records(path, 'fast', 24, .08), [row])
            for threshold in [None, 0, .02, float('nan')]:
                with self.assertRaises(ValueError):
                    load_records(path, 'fast', 24, threshold)
            for change in [dict(seed=587), dict(min_samples=8), dict(threshold=None)]:
                path.write_text(json.dumps(row) + '\n' + json.dumps(dict(row, frame=1, **change)))
                with self.assertRaises(ValueError):
                    load_records(path, 'fast', 24, .08)

    def test_reference_and_movie_must_have_identical_grade(self):
        with TemporaryDirectory(dir='.') as d:
            ref = Path(d) / '090.png'
            ref.write_bytes(b'proof')
            self.assertIsNone(reference_grade(ref))
            ref.with_suffix('.json').write_text(json.dumps(dict(studio_grade=GRADE, spp=2048,
                reference_sha256=hashlib.sha256(ref.read_bytes()).hexdigest())))
            path = Path(d) / 'phone.jsonl'
            row = dict(frame=0, spp=96, seconds=1., oidn=True, device=['GPU'])
            path.write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                load_records(path, 'phone', grade=reference_grade(ref))
            row['studio_grade'] = GRADE
            path.write_text(json.dumps(row))
            self.assertEqual(load_records(path, 'phone', grade=reference_grade(ref)), [row])
            ref.write_bytes(b'wrong file')
            with self.assertRaises(ValueError):
                reference_grade(ref)

    def test_effective_spp_counts_fresh_paths_including_partial_frames(self):
        details = dict(width=3, height=4, frames=2, requested_spp=256,
                       temporal_observation_paths=60, temporal_guide_paths=4, temporal_repair_paths=14)
        self.assertEqual(traced_spp(details), 3.25)
        for invalid in (dict(frames=0), dict(temporal_repair_paths=-1), dict(temporal_guide_paths=None)):
            with self.assertRaises(ValueError):
                traced_spp(dict(details, **invalid))

    def test_single_trial_requires_final_clean_record_and_valid_wall_time(self):
        run = dict(run='1', seconds='5.99', chosen_median='False', record='fast_trial_1')
        log = '2026-12-20 00:00:00 102 fast_trial_1 wall 6.1 exit 0 overlap []'
        self.assertEqual(single_trial([run], log), 5.99)
        for bad in ['', log.replace('6.1', '4.9'), log.replace('6.1', '601'),
                    log.replace('exit 0', 'exit 1'), log.replace('fast_trial', 'other'),
                    log + '\n' + log.replace('[]', "[(120, 'ffmpeg')]")]:
            with self.assertRaises(ValueError):
                single_trial([run], bad)
        for bad in [[run, run], [dict(run, chosen_median='True')], [dict(run, seconds='nan')]]:
            with self.assertRaises(ValueError):
                single_trial(bad, log)

    def test_no_ratio_without_actual_match(self):
        for pair in [(37.26, 38.29), (32.2351, 32.2449), (32.2349, 32.2351),
                     (float('inf'), float('inf')), (float('nan'), 32.)]:
            self.assertFalse(same_db(*pair))
            self.assertEqual(ratios(True, [], 2., 5., 1., *pair), (None, None))

    def test_publish_ratios_only_with_isolation_and_parity(self):
        self.assertEqual(ratios(True, [], 2., 5., 1., 32.24252, 32.23947), (2.5, 3.))
        self.assertEqual(ratios(False, [], 2., 5., 1., 32.24252, 32.23947), (None, None))
        self.assertEqual(ratios(True, [('1', 'ffmpeg')], 2., 5., 1., 32.24252, 32.23947), (None, None))

    def test_timing_selection(self):
        runs = [dict(run=str(i), seconds=t, chosen_median=str(i == 1))
                for i, t in enumerate((2., 3., 1.), 1)]
        self.assertEqual(chosen_median(runs), 2.)
        for change in [dict(seconds=float('nan')), dict(run='2'), dict(seconds=4.), dict(chosen_median='False')]:
            with self.assertRaises(ValueError):
                chosen_median([dict(runs[0], **change), *runs[1:]])

    def test_isolation_includes_the_other_two_runs(self):
        runs = [dict(run=str(i), record=f't{i}', seconds=t, chosen_median=str(i == 1))
                for i, t in enumerate((2., 3., 1.), 1)]
        log = '\n'.join('date time 111 ' + line for line in [
            'locked group a', 't1 wall 2.1 exit 0 overlap []', 't2 wall 3.1 exit 0 overlap []',
            'release group a held 5.3', 'locked group b', 't3 wall 1.1 exit 0 overlap []',
            'release group b held 1.3'])
        self.assertEqual(isolated_median(runs, log), 2.)
        for bad in [log.replace('3.1 exit 0 overlap []', '3.1 exit 0 overlap [busy]'),
                    log.replace('3.1', '1.1'), log.replace('5.3', '601'),
                    log.replace('t3 wall', 't2 wall'), log.replace('release group b', 'release group c'),
                    log.replace('locked group b', 'waiting group b'), log.rpartition('\n')[0]]:
            with self.assertRaises(ValueError):
                isolated_median(runs, bad)
        with self.assertRaises(ValueError):
            isolated_median([*runs[:2], dict(runs[2], record='t1')], log)

    def test_reject_mixed_or_incomplete_timings(self):
        first = dict(seconds=1., encode_seconds=.3, part='phone-000-001.mp4', device=['GPU'],
                     blender='5', render_overlap=[], encode_overlap=[])
        last = dict(first, encode_seconds=0.)
        check_chunks('phone', [first, last], True)
        for change in [dict(encode_seconds=.3), dict(part='phone-000-002.mp4'), dict(blender='6'),
                       dict(device=['other']), dict(seconds=float('inf')), dict(render_overlap=['test']),
                       dict(encode_overlap=['test'])]:
            with self.assertRaises(ValueError):
                check_chunks('phone', [first, dict(last, **change)], True)

    def test_isolated_run_retries_same_frames_and_yields_to_active_renderer(self):
        bad = [dict(frame=0, part='phone-000-000.mp4', render_overlap=[['7', 'ffmpeg']], encode_overlap=[])]
        self.assertTrue(has_overlap(bad))
        clean = [dict(bad[0], render_overlap=[])]
        self.assertFalse(has_overlap(clean))
        with TemporaryDirectory(dir='.') as d, patch('cycles_movie.lease') as lease, \
                patch('cycles_movie.time.sleep'), patch('cycles_movie.renderers') as active, \
                patch('cycles_movie.render_chunk', side_effect=[bad, clean, RuntimeError('end')]) as render:
            lease.return_value.__enter__.return_value.left.return_value = 100
            active.side_effect = [set(), {('7', 'ffmpeg')}, set(), set()]
            with self.assertRaisesRegex(RuntimeError, 'end'):
                movie('phone', Path('film.blend'), Path(d), isolated=True)
            self.assertEqual(lease.call_count, 2)
            self.assertEqual([call.args[3] for call in render.call_args_list], [0, 0, 1])
            self.assertEqual(json.loads((Path(d) / 'phone.jsonl').read_text()), clean[0])

    def test_resume_after_partial_chunk_and_charge_encode_once(self):
        class FakeBatch:
            def run(self, command, name, stdout=None, **kwargs):
                if command[0] == 'blender':
                    self.frames = command[-2]
                    for i in [80, 81]:
                        row = dict(frame=i, spp=96, seconds=3., oidn=True, device=['GPU'], path='temp')
                        print('CYCLESJSON', json.dumps(row), file=stdout)
                elif command[0] == 'ffmpeg':
                    self.length = command[command.index('-frames:v') + 1]
                return 0, set()
        runner = FakeBatch()
        with TemporaryDirectory(dir='.') as d:
            rows = render_chunk(runner, 'phone', 'test.blend', 80, Path(d), Path(d))
        self.assertEqual(runner.frames.split(','), list(map(str, range(80, 160))))
        self.assertEqual(runner.length, '2')
        self.assertEqual(rows[0]['part'], 'phone-080-081.mp4')
        self.assertGreater(rows[0]['encode_seconds'], 0.)
        self.assertEqual(rows[1]['encode_seconds'], 0.)


if __name__ == '__main__':
    unittest.main()
