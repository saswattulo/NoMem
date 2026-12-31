"""Dependency-free smoke tests using invented texts, not real domain evidence."""
import json
import tempfile
import unittest
from pathlib import Path

from nomem import ScriptCounter
from prepare_contractnli import convert
from run import read_corpora, run_corpus, profile_lookup
from compare import pair, cluster_ci


def fixture():
    texts = ["The cobalt widget is stored in cabinet Zeta.",
             "The amber widget is stored in cabinet Delta.",
             "The violet widget has no assigned owner."]
    text = "\n".join(texts)
    spans = []
    at = 0
    for s in texts:
        spans.append([at, at+len(s)])
        at += len(s)+1
    return {"documents":[{"id":1,"text":text,"spans":spans,"annotation_sets":[{"annotations":{
        "q1":{"choice":"Entailment","spans":[0]},
        "q2":{"choice":"NotMentioned","spans":[]}
    }}]}], "labels":{"q1":{"hypothesis":"cobalt widget cabinet Zeta"},
                     "q2":{"hypothesis":"Who owns the silver widget?"}}}


class ResearchSmoke(unittest.TestCase):
    def test_adapter_runner(self):
        corpus = list(convert(fixture(),"dev"))[0]
        self.assertEqual(corpus["queries"][0]["gold"], ["0"])
        rows = run_corpus(corpus,"rules",4000,ScriptCounter(),None,{})
        self.assertEqual(len(rows),2)
        self.assertEqual(rows[0]["context_recall"],1.0)
        self.assertIsNone(rows[1]["r200"])
        self.assertTrue(all(r["tokens"] <= 4000 for r in rows))
        self.assertEqual(pair(rows,rows), [(r,r) for r in rows])
        self.assertIsNone(cluster_ci(pair(rows,rows),"context_recall")["ci95"])

    def test_alias_and_ambiguity(self):
        profile={"domains":{"legal":{"a":["widget","gadget"],"b":["door","gate"]}}}
        self.assertEqual(profile_lookup(profile,"legal","widget"),("widget gadget",True))
        self.assertEqual(profile_lookup(profile,"legal","widget door"),("widget door",False))
        self.assertEqual(profile_lookup(profile,"medical","widget"),("widget",False))

    def test_split_leakage(self):
        c = list(convert(fixture(),"dev"))[0]
        other = c | {"corpus_id":"duplicate","split":"test"}
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"input.jsonl"
            path.write_text(json.dumps(c)+"\n"+json.dumps(other)+"\n")
            with self.assertRaisesRegex(ValueError,"group split leakage"):
                read_corpora(path)

    def test_invalid_span(self):
        bad=fixture()
        bad["documents"][0]["spans"][0]=[0,9999]
        with self.assertRaisesRegex(ValueError,"invalid span"):
            list(convert(bad,"dev"))


if __name__ == "__main__":
    unittest.main()
