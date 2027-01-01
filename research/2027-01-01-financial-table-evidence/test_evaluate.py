import unittest
from layout import Page,baseline,layout
from prepare import apply_reviews
from evaluate import score,run_arm,summary
from nomem import ScriptCounter
from test_layout import SAMPLE

class EvidenceTests(unittest.TestCase):
    def test_no_credit_for_same_page_or_repeated_headers(self):
        q={"items":[[[0,5,8]],[[0,8,10]]],"pages":[0]}
        b={"a":{"ranges":[[0,0,4]]},"b":{"ranges":[[0,5,8],[0,5,8]]},
           "c":{"ranges":[[0,8,10]]}}
        self.assertEqual(score(q,["a"],b),dict(item_recall=0.,word_recall=0.,complete=False,page_recall=1.))
        self.assertEqual(score(q,["b"],b)["item_recall"],.5)
        self.assertEqual(score(q,["b","c"],b)["complete"],True)
    def test_manual_no_partial_credit_or_out_of_bounds(self):
        p=Page("a b c d",0)
        def doc(): return {"split":"test","corpus_id":"0","group":"1","pages":[p],
            "baseline":baseline(p),"layout":layout(p),"queries":[
            {"qid":"4","text":"question","auto_exact":False,"label":"unknown","refs":[
                {"evidence_index":0,"page":0,"valid":True,"coarse":True,"ranges":None},
                {"evidence_index":1,"page":0,"valid":True,"coarse":True,"ranges":[[0,2,4]]}]}]}
        tasks=[{"qid":"4","evidence_index":0}]
        rec={"qid":"4","evidence_index":0,"status":"verified","ranges":[[0,0,2]],"note":"visual fixture"}
        o,c=apply_reviews([doc()],tasks,[rec]);self.assertEqual(len(o[0]["queries"][0]["items"]),2)
        with self.assertRaises(ValueError):apply_reviews([doc()],tasks,[rec|{"ranges":[[0,0,5]]}])
        with self.assertRaises(ValueError):apply_reviews([doc()],tasks,[])
        o,c=apply_reviews([doc()],tasks,[rec|{"status":"unresolved","ranges":[]}])
        self.assertEqual(o[0]["queries"][0]["items"],[])
        self.assertEqual(o[0]["queries"][0]["pages"],[0])
    def test_native_runner(self):
        p=Page(SAMPLE,0);r=p.exact("Net income 320 270")
        doc={"split":"dev","corpus_id":"0","group":"0","baseline":baseline(p),"layout":layout(p),
            "queries":[{"qid":"1","text":"What was net income?","auto_exact":True,"items":[[r]],"pages":[0]}]}
        rows=[]
        for a in ("baseline","layout"):rows+=run_arm(doc,a,ScriptCounter(),None)
        s=summary(rows)
        self.assertEqual(s["builds"],2)
        self.assertEqual(s["anchored"]["n"],1)
        self.assertTrue(all(x["tokens"]<=4000 for x in rows))
        self.assertTrue(all(x["packed"]["complete"] for x in rows))
if __name__=="__main__":unittest.main()
