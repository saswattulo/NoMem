import json
from pathlib import Path
import tempfile
import unittest
from judge_score import load_prior, check_pairs, digest, MODEL, OUTPUT_CAP, EXPECTED_SNAPSHOT

class JournalTest(unittest.TestCase):
    def test_reuse_requires_complete_matching_snapshot(self):
        k=digest([MODEL,"user",False,"invented prompt"])
        rows=[dict(status="config",model=MODEL,max_completion_tokens=OUTPUT_CAP),
              dict(status="started",key=k),
              dict(status="success",key=k,response_model=EXPECTED_SNAPSHOT,finish_reason="stop",text="invented answer")]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"prior.jsonl"
            def save():
                p.write_text("".join(json.dumps(r)+"\n" for r in rows))
            save()
            prior,h=load_prior(p)
            self.assertEqual(prior[k]["text"],"invented answer")
            self.assertEqual(len(h),64)
            rows[-1]["response_model"]="different";save()
            with self.assertRaises(ValueError):load_prior(p)
            rows.pop();save()
            with self.assertRaises(ValueError):load_prior(p)
    def test_pair_validation(self):
        a=dict(category="multi-hop",system="baseline",qid="0-1",question="invented q",gold="a",conv=0)
        b=dict(a,system="subject_union")
        self.assertEqual(len(check_pairs([a,b])),1)
        with self.assertRaises(ValueError):check_pairs([a])
        with self.assertRaises(ValueError):check_pairs([a,dict(b,gold="different")])
if __name__=="__main__": unittest.main()
