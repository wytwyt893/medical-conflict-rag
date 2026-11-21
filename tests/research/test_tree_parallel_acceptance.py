"""Tests for the CPU final report's denominators, separate from frozen GPU code."""
from importlib import import_module
import unittest

M=import_module('experiments.02_research.07_treerag_reproduction.tree04_parallel_v1.audit_results')


class AcceptanceTests(unittest.TestCase):
    def test_source_aliases_do_not_double_count_and_never_become_gold(self):
        units={'a':{'equivalence_id':'x'},'b':{'equivalence_id':'x'},'c':{'equivalence_id':'y'}}
        r=M.hint_coverage(['a','b','c'],['b'],units)
        self.assertEqual((r['found'],r['total'],r['fraction']),(1,2,.5))
        self.assertIs(r['human_gold'],False);self.assertIsNone(r['medical_recall'])

    def test_empty_or_unknown_target_rejected(self):
        with self.assertRaises(ValueError):M.hint_coverage([],[],{})
        with self.assertRaises(KeyError):M.hint_coverage(['invented'],[],{})

    def test_support_regex_duplicates_do_not_inflate_labels(self):
        p={'topics':[{'value':'t','ref':'T1'}],
           'observed_conditions':[{'field':'setting','value':'ambulatory','ref':'C1'}]}
        s={'support':[{'field':'t','value':'t','ref':'T1'}]*3}
        rows=M.source_assertions(p,s)
        self.assertEqual(len(rows),2);self.assertEqual(sum(r['source_supported'] for r in rows),1)
        self.assertTrue(all(r['medical_correctness'] is None and not r['human_verified'] for r in rows))

    def test_topic_text_elsewhere_does_not_rescue_wrong_ref(self):
        p={'topics':[{'value':'t','ref':'C1'}],'observed_conditions':[]}
        s={'support':[{'field':'t','value':'t','ref':'T1'}]}
        self.assertFalse(M.source_assertions(p,s)[0]['source_supported'])
