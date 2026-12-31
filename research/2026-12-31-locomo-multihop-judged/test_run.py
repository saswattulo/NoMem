"""Synthetic end-to-end test; mock scores are not benchmark results."""
import unittest
from run import qa
from run import build_conversation, check_pairs, score_one, summarize


class Tests(unittest.TestCase):
    def test_native_pair_and_judge(self):
        sample={"conversation":{
            "session_1_date_time":"10:00 am on 01 January, 2024",
            "session_1":[
                {"speaker":"Ivy","text":"Ivy works on Project Nimbus.","dia_id":"D1:1"},
                {"speaker":"Kai","text":"Project Nimbus uses SQLite.","dia_id":"D1:2"},
                {"speaker":"Ivy","text":"SQLite backups are in Riga.","dia_id":"D1:3"}]},
            "qa":[{"category":1,"question":"Where are Nimbus database backups?","answer":"Riga",
                    "evidence":["D1:2","D1:3"]},
                  {"category":4,"question":"What database?","answer":"SQLite","evidence":["D1:2"]}]}
        rows=build_conversation(0,sample,None)
        self.assertEqual(len(rows),2)
        self.assertEqual(len(check_pairs(rows)),1)
        self.assertTrue(all(r["context_tokens"]<=4000 for r in rows))
        llm=qa.LLM("mock","mock",None)
        scores=[score_one(r,llm) for r in rows]
        self.assertTrue(all("context" not in s and "gold" not in s and "answer" not in s for s in scores))
        self.assertEqual(summarize(scores)["baseline"]["questions"],1)
        self.assertIsNone(summarize(scores)["paired"]["J_95ci_pp"])

    def test_malformed_pair(self):
        with self.assertRaises(ValueError):
            check_pairs([])


if __name__=="__main__":
    unittest.main()
