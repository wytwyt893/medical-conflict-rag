"""CPU-only stop guards and paired-result comparison, using synthetic rows."""
from importlib import import_module
import copy
import unittest

E=import_module('experiments.02_research.07_treerag_reproduction.tree04_semantic_protocol_v2.approved_smoke')
C=import_module('experiments.02_research.07_treerag_reproduction.tree04_semantic_protocol_v2.compare_smoke')
F=import_module('tests.research.test_tree_compact_protocol')


class ExecutionGuardTests(unittest.TestCase):
    def test_cross_row_oxygen_contamination_stops(self):
        a=F.fixture('a','Hospitalised patients, no oxygen therapy (WHO 3)')
        b=F.fixture('b','Hospitalised patients, oxygen therapy (WHO 4–7)')
        row=F.valid_row(a);row['conditions']['oxygen_status']['value']='oxygen_therapy'
        flags=E.contamination_flags({'units':[row]},[a,b])
        self.assertTrue(any(f.get('field')=='oxygen_status' for f in flags))

    def test_same_condition_shared_by_two_rows_is_not_contamination(self):
        a=F.fixture('a');b=F.fixture('b')
        self.assertEqual(E.contamination_flags({'units':[F.valid_row(a)]},[a,b]),[])

    def test_unsupported_condition_without_neighbor_is_ordinary_rejection(self):
        a=F.fixture('a');row=F.valid_row(a);row['conditions']['risk_status']={'value':'with_risk','refs':['C1']}
        self.assertEqual(E.contamination_flags({'units':[row]},[a]),[])
        self.assertTrue(E.G.inspect_row(row,a)['errors'])

    def test_foreign_identity_stops(self):
        a=F.fixture('a');row=F.valid_row(a);row['unit_id']='foreign'
        self.assertEqual(E.contamination_flags({'units':[row]},[a])[0]['code'],'foreign_or_missing_unit_identity')

    def test_unknown_arm_is_na_not_agreement(self):
        a=F.fixture();r=F.valid_row(a)
        self.assertIsNone(C.compare(r,None)['topic_consistent'])

    def test_condition_change_and_refs_change_are_separate(self):
        a=F.fixture();r=F.valid_row(a);s=copy.deepcopy(r)
        s['conditions']['oxygen_status']['value']='oxygen_therapy'
        comparison=C.compare(r,s)
        self.assertFalse(comparison['condition_consistent']);self.assertTrue(comparison['condition_refs_consistent'])
        self.assertEqual(comparison['changed_fields'],['oxygen_status'])

    def test_serialization_order_does_not_change_semantic_signature(self):
        a=F.fixture();r=F.valid_row(a);s=copy.deepcopy(r)
        s['unknown_fields'].reverse();s['conditions']=dict(reversed(list(s['conditions'].items())))
        self.assertTrue(all(C.compare(r,s)[k] for k in ['topic_consistent','condition_consistent','topic_refs_consistent','condition_refs_consistent']))


if __name__=='__main__':unittest.main()
