"""Small, model-free checks for the Colab validation scripts."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prepare import around
from analyze import merge, measure, paired

class ValidationTests(unittest.TestCase):
    def test_same_top_ten(self):
        values=list(range(10))
        self.assertEqual(merge(values,values),values)

    def test_missing_gets_no_credit_and_ties_prefer_independent(self):
        # Independent rank three and contextual rank one both contribute 1/2.
        ind=list(range(10))
        ctx=list(range(10,20))
        self.assertEqual(merge(ind,ctx),[0,1,2,10,3,4,11,5,6,12])

    def test_joint_candidate_combines_both_terms(self):
        self.assertEqual(merge(list(range(10)),[1,0,*range(2,10)])[0],0)
        self.assertEqual(merge(list(range(10)),[1,*range(10,19)])[0],1)

    def test_positive_rank(self):
        q={"relevance":{"g":1}}
        self.assertEqual(measure(q,["g"]+list(range(9))),[1,1,1])
        self.assertEqual(measure(q,[0,1,"g"]+list(range(7,14))),[.5,1,0])
        self.assertEqual(measure(q,list(range(10))),[0,0,0])
        with self.assertRaises(AssertionError):
            measure(q,[0]*10)

    def test_paired_resampling(self):
        result=paired(np.array([[1.,-1.,.25],[-1.,1.,.25],[.5,-.5,.25]]),200)
        np.testing.assert_array_equal(result[0],-result[1,::-1])
        np.testing.assert_array_equal(result[2],[.25,.25])

    def test_never_cross_documents(self):
        docs=[{"chunk_ids":[0,1,2,3]},{"chunk_ids":[4,5]}]
        loc={c:(i,j) for i,d in enumerate(docs) for j,c in enumerate(d["chunk_ids"])}
        self.assertEqual(around(3,loc,docs),[2,3])
        self.assertEqual(around(4,loc,docs,2),[4,5])
        self.assertEqual(around(2,loc,docs),[1,2,3])

if __name__=="__main__":
    unittest.main()
