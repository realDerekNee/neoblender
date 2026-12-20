"""Offline tests. Artificial receipts live in a temporary directory and never access a holdout."""
import unittest,sys,json,os,time,tempfile
from pathlib import Path
from unittest.mock import patch
import delivery13 as d
import delivery_report13 as r
from delivery_review13 import approved
import lane13 as l

class Delivery(unittest.TestCase):
    def setUp(self):
        self.dir=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.temp=Path(self.dir.name)
        self.addCleanup(self.dir.cleanup)
        for obj,k,v in [(d,'DEST',self.temp),(r,'d',self.temp),(r.p,'out',self.temp)]:
            ctx=patch.object(obj,k,v);ctx.start();self.addCleanup(ctx.stop)

    def test_dedicated_interval(self):
        for stamp in (d.START-1,d.STOP,d.STOP+20):
            with patch.object(d.time,'time',lambda:stamp), self.assertRaises(RuntimeError):
                d.checked_now()
        with patch.object(d.time,'time',lambda:d.START), patch.object(d.f,'release') as gate:
            d.checked_now()
            gate.assert_called_once()
        with patch.object(d.time,'time',lambda:d.START), patch.object(d.f,'release',side_effect=RuntimeError('unfrozen')):
            with self.assertRaises(RuntimeError):d.checked_now()
        self.assertEqual(d.STOP-d.START,8160)

    def test_no_access_before_completion(self):
        with patch.object(l,'read',side_effect=AssertionError('premature source read')):
            for key in d.BLIND:
                with self.assertRaises(RuntimeError):d.blind_source(key)

    def test_duplicate_or_expired_ticket(self):
        f=self.temp/'queue.log'
        l.write(dict(owner='123',scene='spring',exclusive=True,head=l.head),self.temp/'lease-spring.json')
        def lines(n):
            return ''.join(f'{d.START+i} {ev} spring {tail}\n' for i,ev,tail in
                           [(0,'REQUEST',''),(1,'TAKE',123),(1+n,'END',123),(2+n,'RETURN',0)])
        f.write_text(lines(569));self.assertTrue(d.exclusive('spring'))
        f.write_text(lines(570))
        with self.assertRaises(AssertionError):d.exclusive('spring')
        f.write_text(lines(5)+lines(5))
        with self.assertRaises(AssertionError):d.exclusive('spring')
        f.write_text(lines(5).replace('RETURN spring 0','RETURN spring 76'))
        self.assertFalse(d.exclusive('spring'))

    def test_manifest_omits_wrong_version(self):
        l.write(dict(d.registry(),head='other'),self.temp/'registry.json')
        self.assertFalse(d.complete_suite())
        with self.assertRaises(AssertionError):d.bind()

    def test_regression_and_public_tables_are_different(self):
        self.assertEqual(len(r.PAIRS),10)
        self.assertTrue(set(d.BLIND)<set(r.PAIRS))
        self.assertEqual(set(d.FIRST)-set(r.PAIRS),{'film','volume','water','speaker_light'})
        self.assertEqual(len(r.DESC),10)
        self.assertTrue(set(d.BLIND).isdisjoint(d.FIRST))

    def test_perfume_missing_review(self):
        with patch('delivery_review13.folder',self.temp):
            cy={'tag':'cycles'}
            self.assertEqual(approved([cy,{'tag':'auto0.01'}]),[cy])

    @patch.object(d,'verify')
    @patch.object(d,'bind')
    @patch.object(d,'receipts',return_value={})
    @patch.object(r,'physical',return_value=True)
    def test_no_false_delivery(self,*unused):
        r.render()
        out=l.read(self.temp/'results.json')
        self.assertEqual(out['status'],'incomplete')
        self.assertIsNone(l.read(self.temp/'internal.json'))
        self.assertFalse(out['holdout_win'])
        self.assertEqual(len(out['suite']['scenes']),10)
        for item in out['suite']['scenes']:
            self.assertIsNone(item['x'])
            self.assertEqual(item['build'],l.head)
            self.assertTrue(item['source'].endswith(tuple(str(i) for i in range(2,16))))
            for field in ['en','zh','detail_en','detail_zh','id']:self.assertTrue(item[field])

if __name__=='__main__':unittest.main()
