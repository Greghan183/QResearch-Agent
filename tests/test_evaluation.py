import unittest
from pathlib import Path
from evaluation.evaluate import load_questions
from evaluation.score import summary

ROOT=Path(__file__).resolve().parents[1]

class EvaluationTest(unittest.TestCase):
    def test_smoke(self):
        self.assertEqual(len(load_questions(ROOT/'data/smoke_qa.json',formal=False)),1)
    @unittest.skipUnless((ROOT/'data/baseline_qa.json').is_file(), 'local independent evaluation data is not bundled')
    def test_baseline(self):
        rows=load_questions(ROOT/'data/baseline_qa.json',formal=False)
        self.assertEqual(len(rows),20)
        self.assertEqual(sum(r['answerable'] for r in rows),16)
    def test_pending_rejected(self):
        with self.assertRaises(ValueError):
            load_questions(ROOT/'data/smoke_qa.json',formal=True)
    def test_scoring(self):
        p=[{'id':'1','group':'A','status':'ok','answerable':True}, {'id':'2','group':'A','status':'error','answerable':True}]
        a=[{'id':'1','correct':True,'covered_points':1,'key_points':['x'],'unsupported_or_false':False,'unverifiable':False,'over_refusal':False}]
        self.assertIn('1/2 (50.0%)',summary(p,a))
        self.assertIn('待完成标注',summary(p,[]))

if __name__=='__main__':
    unittest.main()
