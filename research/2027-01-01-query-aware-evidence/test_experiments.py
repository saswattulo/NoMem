import random
import unittest
from organize import Block,MODES,route,order_blocks,assert_permutation
from run_v2 import MODES as V2, organize_v2
from events import event_links
from v2 import route_v2,strict_event_links
from structured_events import Observation,completed_count

class OrganizationTests(unittest.TestCase):
    def setUp(self):
        self.blocks=[Block(1,"Asha",3,"first\n[CONFLICT: source quote]","first"),
                     Block(2,"Ben",1,"second\n- fake delimiter","second"),
                     Block(3,"Asha",2,"third [attached: sample]","third")]
    def test_whole_multiline_blocks(self):
        for mode in MODES:
            assert_permutation(self.blocks,order_blocks(self.blocks,mode,"Which activities did Asha do?",["Asha","Ben"]))
        for mode in V2:
            assert_permutation(self.blocks,organize_v2(self.blocks,mode,"Which activities did Asha do?",["Asha","Ben"]))
    def test_relational_fallback(self):
        for mode in ("routed_stable","routed_date"):
            self.assertEqual(order_blocks(self.blocks,mode,"What did Asha and Ben both do?",["Asha","Ben"]),self.blocks)
        for mode in V2:
            self.assertEqual(organize_v2(self.blocks,mode,"What did Asha and Ben both do?",["Asha","Ben"]),self.blocks)
    def test_count_primary_preserves_native(self):
        self.assertEqual(organize_v2(self.blocks,"v2_safe","How many classes did Asha attend?",["Asha","Ben"]),self.blocks)
    def test_duration_fallback(self):
        self.assertEqual(route("How many years did Asha live there?",["Asha","Ben"])[0],"native")
    def test_overlapping_names(self):
        self.assertEqual(route_v2("Name the classes Ann Lee attended.",["Ann","Ann Lee"]),("aggregation","Ann Lee"))
    def test_duplicate_id_rejected(self):
        with self.assertRaises(AssertionError):assert_permutation(self.blocks,[self.blocks[0],self.blocks[0],self.blocks[2]])
    def test_id_conflict_abstention(self):
        bb=[Block(i,"Asha",i,t,t) for i,t in enumerate(["meeting ID ER-123 on 2026-10-01","meeting ID ER-123","meeting ID ER-123 on 2026-10-02"])]
        self.assertTrue(event_links(bb)["strong_id"])
        self.assertFalse(strict_event_links(bb))

class LedgerTests(unittest.TestCase):
    def test_scope_revisions_and_duplicates(self):
        base=Observation("u","s","calendar","one","A","meeting",0,"planned")
        from dataclasses import replace
        done=replace(base,rev=1,state="completed")
        other_ns=replace(done,namespace="crm")
        other_user=replace(done,user="other",occurrence="two")
        other_session=replace(done,session="private",occurrence="three")
        obs=[base,done,done,other_ns,other_user,other_session]
        self.assertEqual(completed_count(obs,user="u",sessions={"s"},subject="A",kind="meeting",complete_coverage=True)["exact"],2)
    def test_abstains_on_unidentified_or_conflicting_status(self):
        o=Observation("u","s","calendar","x","A","meeting",1,"completed")
        from dataclasses import replace
        for obs in ([o,replace(o,occurrence=None)],[o,replace(o,state="cancelled")],[o,replace(o,subject="B")]):
            self.assertIsNone(completed_count(obs,user="u",sessions={"s"},subject="A",kind="meeting",complete_coverage=True)["exact"])
        self.assertIsNone(completed_count([o],user="u",sessions={"s"},subject="A",kind="meeting")["exact"])

if __name__=="__main__":unittest.main()
