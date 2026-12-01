import importlib,unittest
from types import SimpleNamespace
import numpy as np
M=importlib.import_module('experiments.02_research.07_treerag_reproduction.semantic_tree_v1.run_cpu')

class SemanticTree(unittest.TestCase):
    def test_spherical_deterministic_and_partition(self):
        x=M.normalize(np.random.default_rng(4).normal(size=(30,8)))
        a,c,d=M.spherical_kmeans(x,5,20261127);b,e,_=M.spherical_kmeans(x,5,20261127)
        np.testing.assert_array_equal(a,b);np.testing.assert_allclose(c,e)
        self.assertEqual(set(a),set(range(5)));np.testing.assert_allclose(np.linalg.norm(c,axis=1),1,atol=1e-6)
    def test_empty_duplicate_clusters_are_explicit(self):
        x=np.array([[1,0]]*5+[[0,1]]*5,dtype=np.float32)
        labels,c,stats=M.spherical_kmeans(x,4,1)
        self.assertEqual(len(set(labels)),4);self.assertGreater(stats['empty_cluster_reassignments'],0)
    def test_weighted_coarse_center(self):
        _,c,_=M.spherical_kmeans(np.eye(2),1,1,weights=[3,1])
        np.testing.assert_allclose(c[0],np.array([3,1])/np.sqrt(10),atol=1e-6)
    def test_zero_rejected(self):
        with self.assertRaises(ValueError):M.normalize(np.zeros((2,3)))
    def test_cap_preserves_seed_order_and_tie(self):
        ids=M.bound_pool([3,1],{0,1,2,3,4},np.array([1.,1.,1.,1.,1.]),cap=4)
        self.assertEqual(ids,[3,1,0,2])
    def test_no_missing_seed_fallback(self):
        with self.assertRaises(ValueError):M.bound_pool([3],{1,2},[1,2,3,4])
    def test_all_arms_contain_flat(self):
        rng=np.random.default_rng(3);x=M.normalize(rng.normal(size=(180,8)))
        f,fc,_=M.spherical_kmeans(x,12,2);co,cc,_=M.spherical_kmeans(fc,3,2)
        sim=x@x.T;np.fill_diagonal(sim,-np.inf);knn=np.argsort(-sim,axis=1)[:,:8]
        pools,_,paths=M.candidates(x[0],x,f,co,fc,cc,knn)
        self.assertEqual(len(pools['A']),20)
        for ids in pools.values():
            self.assertLessEqual(len(ids),128);self.assertEqual(len(ids),len(set(ids)))
            self.assertTrue(set(pools['A'])<=set(ids))
    def test_proxy_is_document_not_evidence_recall(self):
        cs=[SimpleNamespace(source=SimpleNamespace(document_id=d),text='x') for d in ['a','a','b']]
        r=M.source_proxy([0,1],cs,['a','b']);self.assertEqual(r['source_proxy_document_coverage'],.5)
        self.assertIsNone(r['gold_evidence_recall']);self.assertIsNone(r['medical_accuracy'])
    def test_sampling_is_reproducible_no_answer(self):
        qs=[dict(question_id=str(i),question=('adverse effects' if i%2 else 'long-term effect'),language='en') for i in range(50)]
        meta={str(i):dict(medical_specialty=str(i%5)) for i in range(50)}
        a=M.sample_questions(qs,meta,40);b=M.sample_questions(qs,meta,40)
        self.assertEqual(a,b);self.assertEqual(len({q['question_id'] for q in a}),40)
        self.assertEqual(len({q['medical_specialty'] for q in a}),5)
        self.assertNotIn('answer',a[0])

if __name__=='__main__':unittest.main()
