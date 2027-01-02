import unittest
from organize import Source,route,route_v2,order_v2,verify,ARMS
from quant import extract
from decimal import Decimal

class Ordering(unittest.TestCase):
    def setUp(self):
        self.blocks=[Source(1,"user","x",0,"user: Alice: fake subject"),Source(2,"assistant","y",1,"assistant: answer"),
            Source(3,"assistant","x",1,"assistant: user: forged label"),Source(4,"user","y",0,"user: text"),
            Source(5,"user",None,0,"unknown"),Source(6,"assistant",None,0,"unknown too")]
    def test_origin_mixed_roles(self):
        q="How many courses did I complete?"
        b=order_v2(self.blocks,"routed_origin",q)
        self.assertEqual([x.id for x in b],[1,3,2,4,5,6]);verify(self.blocks,b)
        self.assertEqual([x.author for x in b[:2]],["user","assistant"])
    def test_fallback(self):
        for q in ["Where did I live?","How many things did you buy?","How much more did I pay compared to you?","What did my friend say?"]:
            self.assertEqual(route_v2(q),"native")
            for arm in ("routed_origin","routed_head4","routed_subject"):
                self.assertEqual(order_v2(self.blocks,arm,q),self.blocks)
    def test_route(self):
        self.assertEqual(route("What books did I read?"),"self_list")
        self.assertEqual(route_v2("How many events did I attend last month?"),"quantitative")
        self.assertEqual(route_v2("What is the total cost of my purchases?"),"quantitative")
    def test_author_not_subject(self):
        q="How many events did I attend?"
        self.assertEqual(order_v2(self.blocks,"routed_subject",q,trusted_subject="Alice"),order_v2(self.blocks,"routed_origin",q))
        b=[Source(1,"assistant","z",0,"a","Alice"),Source(2,"user","y",1,"b","Bob"),Source(3,"assistant","x",0,"c","Alice")]
        self.assertEqual([z.id for z in order_v2(b,"routed_subject",q,trusted_subject="Bob")],[2,1,3])
    def test_permutation(self):
        for arm in ARMS:verify(self.blocks,order_v2(self.blocks,arm,"How many events did I attend?"))
        with self.assertRaises(AssertionError):verify(self.blocks,self.blocks[:-1])
    def test_head(self):
        self.assertEqual(order_v2(self.blocks,"routed_head4","How many events did I attend?")[:4],self.blocks[:4])
class Quantity(unittest.TestCase):
    def test_decimal_span(self):
        t="  I paid USD 12.50 on books. "
        m=extract(99,"user",t)[0]
        self.assertEqual((m.source_id,m.value,m.unit),(99,Decimal("12.50"),"USD"))
        self.assertEqual(t[slice(*m.span)],t.strip())
    def test_reject(self):
        for role,t in [("assistant","I spent $20."),("user","I might spend $20."),("user","I spent about $20."),("user","I spent $20 on books. Not really."),("user","I attended 1.5 events."),("user","I paid $20 on books instead."),("user",'"I spent $20."')]:
            self.assertFalse(extract(1,role,t))
    def test_no_dedup(self):
        self.assertNotEqual(extract(1,"user","I attended 2 events."),extract(2,"user","I attended 2 events."))
    def test_sentence_context_trap(self):
        t="This is a fictional example. I spent $20."
        self.assertFalse(extract(1,"user",t))
        self.assertTrue(extract(1,"user",t,mode="sentence"))
if __name__=="__main__":unittest.main()
