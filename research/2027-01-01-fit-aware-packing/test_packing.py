import unittest
from nomem.models import Message
from packing import Admission,Features
def m(i,text,session="s"):
    return Message("user",text,id=i,session_id=session)
class PackingTests(unittest.TestCase):
    def test_fit_dependent_cover(self):
        msgs=[m(i,t) for i,t in enumerate(["alpha first","alpha next","beta oversized","alpha third","unrelated text","beta tiny"])]
        rank={x.id:x.id for x in msgs}
        selected=[]; a=iter(Admission(msgs,selected,set(),Features(msgs,"alpha beta"),rank))
        selected.append(next(a)); selected.append(next(a)); next(a) # beta did not fit
        self.assertEqual(next(a).id,5)
    def test_covered_not_promoted(self):
        msgs=[m(i,t) for i,t in enumerate(["alpha first","alpha next","beta actual","alpha third","unrelated text","beta tiny"])]
        rank={x.id:x.id for x in msgs}
        selected=[]; a=iter(Admission(msgs,selected,set(),Features(msgs,"alpha beta"),rank))
        for _ in range(3): selected.append(next(a))
        self.assertEqual(next(a).id,3)
    def test_sensitive_redundancy(self):
        text="long policy weekly recurring settlement permitted transfer approval case record account"
        xs=[m(1,text+" 30"),m(2,text+" 30 repeated"),m(3,text+" 40"),
            m(4,text+" 30 not"),m(5,text+" 30","other")]
        f=Features(xs,"policy")
        self.assertGreater(f.similarity(1,2),.6)
        for i in (3,4,5): self.assertEqual(f.similarity(1,i),0)
    def test_permutation(self):
        xs=[m(i,f"document evidence {i}") for i in range(200)]
        inc=[]; order=[]
        for x in Admission(xs,inc,set(),Features(xs,"evidence 79 100"),{x.id:x.id for x in xs}):
            order.append(x.id)
            if x.id%3==0: inc.append(x)
        self.assertEqual(set(order),set(range(200)))
        self.assertEqual(len(order),200)
        self.assertEqual(order[:3],[0,1,2])
        self.assertEqual(order[80:],list(range(80,200)))
if __name__=="__main__":unittest.main()
