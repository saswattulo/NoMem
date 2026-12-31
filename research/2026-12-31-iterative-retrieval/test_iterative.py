"""Offline mechanical tests: bounded hops, provenance, scope and budget."""
import sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from nomem import NoMem, ApproxCounter, RetrievalConfig
from nomem.models import Message
from nomem.retrieval import Hit
from iterative import BridgeIndex, IterativeSearch, MODES

class Tests(unittest.TestCase):
    def test_three_hop_chain(self):
        # Controlled rank lists isolate the expansion mechanism from matching.
        texts=["Alice works on Project Atlas.", "Project Atlas uses PostgreSQL.",
               "PostgreSQL is hosted in Frankfurt."] + [
               f"Unrelated chat item {i}." for i in range(30)]
        messages=[Message("user",t,id=i+1) for i,t in enumerate(texts)]
        index=BridgeIndex(messages)
        calls=[]
        def search(q,k,now,scope):
            calls.append((q,scope))
            if q=="Where is Alice's project database hosted?":
                selected=[messages[0]]
            elif "atlas" in q.lower():
                selected=[messages[1]]
            elif "postgresql" in q.lower():
                selected=[messages[2]]
            else:
                selected=[]
            return [Hit(m,1.0,["keyword#1"]) for m in selected]
        f=IterativeSearch(search,index)
        q="Where is Alice's project database hosted?"
        f.mode="baseline"
        self.assertEqual([h.message.id for h in f(q,200,0,"scope")],[1])
        f.mode="entity2"
        self.assertIn(2,[h.message.id for h in f(q,200,0,"scope")])
        f.mode="hybrid3"
        hits=f(q,200,0,"scope")
        self.assertIn(3,[h.message.id for h in hits])
        self.assertLessEqual(f.calls,5)
        self.assertTrue(any("hop3" in " ".join(h.reasons) for h in hits))
        self.assertTrue(all(s=="scope" for _,s in calls))

    def test_scope_and_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=str(Path(tmp)/"mem.db")
            mem=NoMem(user_id="alice",session_id="a",db=db,max_tokens=4000,
                      counter=ApproxCounter(),retrieval_top_k=200,
                      retrieval=RetrievalConfig(pool=200),strict_budget=True)
            other=NoMem(user_id="bob",session_id="b",db=db,counter=ApproxCounter())
            messages=[mem.add("user",t) for t in
                ["Alice works on Project Atlas.","Project Atlas uses PostgreSQL.",
                 "PostgreSQL is hosted in Frankfurt."]+[f"Unrelated chat item {i}." for i in range(25)]]
            secret=other.add("user","Project Atlas is hosted in SecretCrossTenantCity.")
            other.close()
            native=mem.retriever.search
            wrapper=IterativeSearch(native,BridgeIndex(messages))
            mem.retriever.search=wrapper
            q="Where is Alice's project database hosted?"
            for mode in MODES:
                wrapper.mode=mode
                hits=mem.search_hits(q,200)
                self.assertNotIn(secret.id,[h.message.id for h in hits])
                self.assertLessEqual(wrapper.calls,5)
                self.assertLessEqual(len(hits),200)
                ctx=mem.build_context(query=q)
                self.assertNotIn("SecretCrossTenantCity",ctx.text)
                self.assertLessEqual(ctx.tokens_used,4000)
                again=mem.search_hits(q,200)
                self.assertEqual([h.message.id for h in hits],[h.message.id for h in again])
            mem.close()

if __name__=="__main__": unittest.main()
