"""Invented transcript tests, no external services."""
import unittest
from nomem.models import Message
from nomem.retrieval import Hit
from topic_index import TopicIndex

class Embed:
    def encode(self,texts):
        return [[float(t.lower().count(w)) for w in ("hike","paint","work","river")]
                for t in texts]

class CoverageTest(unittest.TestCase):
    def setUp(self):
        self.messages=[Message("user",s,id=i+1,created_at=1000+i*1000,session_id="a")
                       for i,s in enumerate(["Asha: I hike by the river",
                         "Ben: I work on motors","Asha: I hike with friends",
                         "Ben: I paint canvases","Asha: I paint landscapes",
                         "Asha: I hike to waterfalls","Ben: I hike alone",
                         "Asha: I work at a studio"])]
        self.index=TopicIndex(self.messages,Embed())
        self.base=[Hit(m,1.,["native"]) for m in self.messages[:6]]
    def test_no_subject_is_noop(self):
        a,b,d=self.index.query("What happened while hiking?",self.base,6)
        self.assertIs(a,self.base);self.assertIs(b,self.base);self.assertFalse(d["active"])
    def test_subject_matching_membership_and_determinism(self):
        a,b,d=self.index.query("What does Asha hike and paint?",self.base,8)
        self.assertTrue(d["active"]);self.assertEqual(d["subjects"],1)
        self.assertEqual({h.message.id for h in a},{h.message.id for h in b})
        self.assertEqual([h.message.id for h in a[:5]],[h.message.id for h in self.base[:5]])
        self.assertEqual(len(b),len({h.message.id for h in b}))
        self.assertEqual([h.message.id for h in b],[h.message.id for h in self.index.query("What does Asha hike and paint?",self.base,8)[1]])
    def test_two_subjects(self):
        a,b,d=self.index.query("What do Asha and Ben paint?",self.base,8)
        self.assertEqual(d["subjects"],2);self.assertEqual({h.message.id for h in a},{h.message.id for h in b})
    def test_reject_foreign_session(self):
        other=Message("user","Asha: work",id=44,session_id="b")
        with self.assertRaises(ValueError):
            TopicIndex([*self.messages,other],Embed())
        with self.assertRaises(ValueError):
            self.index.query("What does Asha do?",[Hit(other,1.,[])],8)
    def test_partial_label_no_match(self):
        self.assertFalse(self.index.query("What did Ashanti paint?",self.base,8)[2]["active"])

if __name__=="__main__": unittest.main()
