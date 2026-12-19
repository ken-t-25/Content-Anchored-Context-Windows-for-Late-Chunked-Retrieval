"""Lightweight arithmetic, alignment and serialization checks, no model loads."""
import json,random,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from validation_scores import KS,PROTOCOL,COUNT,merge,fusion,token_window,candidates,borrow,compare
from validation_gpu import window,rrf
from evaluate_validation import tables
from validation_scores import unique_cost
from evaluate_transfer import adjacent,add_secondary,clustered,missed_answers
from score_diagnostics import decompose
from analyze import paired

class Template:
    @staticmethod
    def build_inputs_with_special_tokens(ids):
        return [101,*ids,102]

class FollowupTests(unittest.TestCase):
    def test_reachability_does_not_count_displaced_hits_twice(self):
        r=missed_answers("example","m",100,80,90,7,3)
        self.assertEqual((r["reachable_share"],r["net_gain"],r["final_hits"]),(.5,4,84))
        self.assertIsNone(missed_answers("example","m",10,10,10,0,0)["reachable_share"])
        with self.assertRaises(AssertionError):
            missed_answers("example","m",100,80,90,11,0)
    def test_transition_accounting(self):
        v=np.array([[0,0,0],[.5,1,0],[1,1,1],[0,0,0]])
        w=np.array([[1,1,1],[0,0,0],[.5,1,0],[0,0,0]])
        parts=decompose({"independent":v,"other":w},"other")
        self.assertEqual([p["n"] for p in parts],[1,1,1,1])
        self.assertEqual([p["contribution"] for p in parts],[.25,-.125,-.125,0])

    def test_external_components(self):
        ids=[f"d_{i}" for i in range(10)]+["another_0"]
        self.assertEqual(adjacent(ids,[9]),[8,9])
        self.assertEqual(adjacent(ids,[10]),[10])
        seeds=list(range(10))
        raw=[1-i*.04 for i in seeds]
        ranks={"independent":seeds,"k3":seeds}
        other=add_secondary(ids,ranks,["q",seeds,raw,raw])
        self.assertEqual(other,dict(k10=seeds,cos10=seeds,cos3=seeds))
        with self.assertRaises(AssertionError):
            add_secondary(ids,ranks,["q",seeds,raw[::-1],raw])

    def test_source_resampling(self):
        self.assertEqual(clustered(["one","one"],[.5,.7]),(None,None))
        np.testing.assert_allclose(clustered(["one","one","two"],[1,0,-1]),[-1,.5])
    def test_shared_window_accounting(self):
        self.assertEqual(unique_cost([0,1,2],["A","A","B"],[90,90,120]),(2,210))
    def test_rank_replay(self):
        rng=random.Random(505)
        a=list(range(10))
        for i in range(40):
            keys=sorted(rng.sample(range(30),rng.randint(1,22)))
            vals={k:rng.randint(0,5) for k in keys}
            top=sorted(keys,key=vals.get,reverse=True)[:10]
            self.assertEqual(merge(a,top),fusion(a,top,2,1))
            self.assertEqual(rrf(a,keys,vals),merge(a,top))
            self.assertEqual(fusion(a,top,1,0),a)
            self.assertEqual(fusion(a,top,0,1),top)

    def test_no_cross_document(self):
        near={0:[0,1],1:[0,1],3:[3,4],4:[3,4,5]}
        order={j:j for j in range(6)}
        self.assertEqual(candidates([1,3,4],near,order,2),[0,1,3,4])
        self.assertEqual(candidates([1,3,4],near,order,3),[0,1,3,4,5])

    def test_donor_no_propagation(self):
        vals={1:.875,2:.125,3:.125}
        near={1:[1,2],2:[1,2,3]}
        out=borrow([1,2],near,vals,2)
        self.assertEqual(out,{1:.875,2:.5,3:.125})
        self.assertEqual(vals[2],.125)

    def test_window_arithmetic(self):
        rng=random.Random(4)
        for _ in range(100):
            keys=list(range(rng.randint(1,7)))
            lengths={k:rng.randint(2,820) for k in keys}
            tok={k:(k+1000,)*lengths[k] for k in keys}
            for k in keys:
                for mode in ("left","right","raw","local","two","three"):
                    u,j=window(k,keys,tok,Template(),mode)
                    a,b=u.spans[j]
                    self.assertEqual(u.token_ids[a:b],tok[k])
                    self.assertEqual(len(u.token_ids),token_window(keys,k,lengths,mode))
                    self.assertLessEqual(len(u.token_ids),1024)
                    if mode=="left":
                        self.assertEqual(j,len(u.spans)-1)
                    if mode=="right":
                        self.assertEqual(j,0)

    def test_singleton_and_duplicate_seeds(self):
        keys=list(range(10))
        near={x:[x] for x in keys}
        raw={k:1.-k*.05 for k in keys}
        methods,work=compare({"relevance":{0:1}},keys,near,{k:k for k in keys},raw,raw,{k:5 for k in keys})
        for k in KS:
            self.assertEqual(methods["k"+str(k)],[1,1,1])
            self.assertEqual(work[k],(k,5*k,1))

    def test_bootstrap_matches_original(self):
        v=np.array([[.1,1,0],[1,1,1],[0,0,0],[.5,1,0],[0,0,0]])
        w=np.roll(v,1,axis=0)
        m,ci=tables("toy",{"independent":v,"k3":w},[])
        expected=paired(w-v)
        self.assertEqual(m[1]["improved"],2)
        np.testing.assert_allclose([[r["lo"],r["hi"]] for r in ci],expected,atol=1e-13)

if __name__=="__main__":
    unittest.main()
