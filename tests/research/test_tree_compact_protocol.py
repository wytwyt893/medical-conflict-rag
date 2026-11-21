"""Synthetic source-bound protocol cases plus read-only, optional real replay."""
import copy
from importlib import import_module
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
B='experiments.02_research.07_treerag_reproduction.tree04_semantic_protocol_v2.'
G=import_module(B+'protocol')
Q=import_module(B+'prepare')
from medical_conflict_rag.contracts import RawOutput


def fixture(uid='synthetic:row:1',scope='Hospitalised cancer patients, no oxygen therapy (WHO 3)'):
    return dict(unit_id=uid,kind='table_recommendation',extraction_status='supported',table_layout='treatment',
        document_id='synthetic:doc',source_key=['synthetic:doc',None,'test','0'*64],parent_chunk_ids=['synthetic:chunk'],
        columns=[dict(column=1,text=scope,complete=True,source_spans=[dict(node_path='./td[1]',start=0,end=len(scope),quote=scope)]),
                 dict(column=3,text='Test-only intervention',complete=True,source_spans=[])],
        context=[dict(kind='topic_heading',row_number=2,text='Anticoagulation',source_spans=[])])


def valid_row(unit):
    fields=dict(setting=dict(value='hospitalized',refs=['C1']),
        oxygen_status=dict(value='no_oxygen_therapy',refs=['C1']),who_scale=dict(value='WHO 3',refs=['C1']))
    return dict(unit_id=unit['unit_id'],topics=[dict(label='anticoagulation',refs=['T1'])],conditions=fields,
        unknown_fields=[f for f in G.FIELDS if f not in fields],not_applicable_fields={})


class CompactProtocolTests(unittest.TestCase):
    def test_registry_drives_each_schema_enum(self):
        props=G.output_schema()['properties']['units']['items']['properties']['conditions']['properties']
        for field,values in G.FIELDS.items():
            self.assertEqual(props[field]['properties']['value']['enum'],values)
        self.assertEqual(set(props),set(G.FIELDS))

    def test_schema_rejects_wrong_enum_pair_without_custom_check(self):
        u=fixture();r=valid_row(u);r['conditions']['setting']['value']='WHO 3'
        with self.assertRaises(ValueError):G.P.T.C.validate_schema(dict(units=[r]),G.output_schema())

    def test_prompt_contains_the_identical_schema(self):
        msgs=G.messages([fixture()]);suffix=msgs[0]['content'].split('\n',1)[1]
        self.assertEqual(json.loads(suffix),G.output_schema())
        inp=json.loads(msgs[1]['content'])['units'][0]
        self.assertEqual(set(inp),{'unit_id','scope_ref','spans'})
        self.assertNotIn('document_id',msgs[1]['content']);self.assertNotIn('node_path',msgs[1]['content'])

    def test_complete_source_valid_row_is_not_human_verified(self):
        u=fixture();raw=RawOutput(json.dumps(dict(units=[valid_row(u)])))
        accepted,diag=G.parse(raw,[u]);self.assertEqual(len(accepted),1)
        self.assertFalse(accepted[0]['human_verified']);self.assertIsNone(accepted[0]['medical_accuracy'])
        self.assertEqual(accepted[0]['source_map']['C1']['source_spans'],u['columns'][0]['source_spans'])

    def test_missing_is_not_silently_unknown(self):
        u=fixture();r=valid_row(u);r['unknown_fields'].remove('age')
        i=G.inspect_row(r,u)
        self.assertTrue(any(e['code']=='missing_output_field' and e['field']=='age' for e in i['errors']))
        self.assertNotIn('age',i['row']['unknown_fields'])

    def test_unknown_null_and_not_applicable_are_distinct(self):
        u=fixture();r=valid_row(u)
        self.assertFalse(G.inspect_row(r,u)['errors'])
        for value in (None,'unknown'):
            bad=copy.deepcopy(r);bad['conditions']['age']=dict(value=value,refs=['C1']);bad['unknown_fields'].remove('age')
            self.assertTrue(G.inspect_row(bad,u)['errors'])
        r['unknown_fields'].remove('age');r['not_applicable_fields']['age']=dict(refs=['C1'])
        self.assertTrue(any(e['category']=='evidence' for e in G.inspect_row(r,u)['errors']))

    def test_not_applicable_requires_actual_source_phrase(self):
        u=fixture(scope='Age: not applicable');r=valid_row(u);r['conditions']={}
        r['unknown_fields']=[f for f in G.FIELDS if f!='age'];r['not_applicable_fields']={'age':dict(refs=['C1'])}
        self.assertFalse(G.inspect_row(r,u)['errors'])

    def test_overlapping_state_rejected(self):
        u=fixture();r=valid_row(u);r['unknown_fields'].append('setting')
        self.assertIn('conflicting_field_states',[e['code'] for e in G.inspect_row(r,u)['errors']])

    def test_spelling_alias_is_auditable_and_does_not_mutate_raw(self):
        u=fixture();r=valid_row(u);r['conditions']['setting']['value']='hospitalised'
        i=G.inspect_row(r,u);self.assertFalse(i['errors']);self.assertEqual(len(i['normalizations']),1)
        self.assertEqual(r['conditions']['setting']['value'],'hospitalised')

    def test_who_typography_does_not_repair_wrong_dimension(self):
        self.assertEqual(G.normalize_value('who_scale','WHO 1-2'),'WHO 1–2')
        self.assertEqual(G.normalize_value('clinical_severity','WHO 1-2'),'WHO 1-2')
        u=fixture();r=valid_row(u);r['conditions']['clinical_severity']=dict(value='WHO 3',refs=['C1'])
        r['unknown_fields'].remove('clinical_severity')
        self.assertTrue(any(e['code']=='value_wrong_field' for e in G.inspect_row(r,u)['errors']))

    def test_performance_status_does_not_infer_from_who_number(self):
        u=fixture();r=valid_row(u);r['conditions']['performance_status']=dict(value='WHO performance status 3',refs=['C1'])
        r['unknown_fields'].remove('performance_status')
        self.assertTrue(any(e['field']=='performance_status' and e['category']=='evidence' for e in G.inspect_row(r,u)['errors']))

    def test_explicit_performance_status_kept_separately(self):
        u=fixture(scope='WHO performance status 2');r=valid_row(u)
        r['conditions']={'performance_status':dict(value='WHO performance status 2',refs=['C1'])}
        r['unknown_fields']=[f for f in G.FIELDS if f!='performance_status']
        self.assertFalse(G.inspect_row(r,u)['errors'])

    def test_ref_to_wrong_cell_or_unknown_id_not_added(self):
        u=fixture()
        for ref in ['C99','C3','other:unit:C1']:
            r=valid_row(u);r['conditions']['setting']['refs']=[ref]
            self.assertTrue(G.inspect_row(r,u)['errors'])

    def test_topic_anchor_is_not_automatically_repaired(self):
        u=fixture();r=valid_row(u);r['topics'][0]['refs']=['C1']
        i=G.inspect_row(r,u);self.assertTrue(i['errors']);self.assertEqual(i['row']['topics'][0]['refs'],['C1'])

    def test_independent_acceptance_and_missing_unit(self):
        u=fixture();v=fixture('synthetic:row:2');w=fixture('synthetic:row:3')
        bad=valid_row(v);bad['conditions']['setting']['value']='cancer_patients'
        accepted,diag=G.parse(RawOutput(json.dumps(dict(units=[valid_row(u),bad]))),[u,v,w])
        self.assertEqual(len(accepted),1);self.assertEqual(diag[-1]['status'],'missing_model_output')

    def test_truncated_valid_json_cannot_be_accepted(self):
        u=fixture()
        with self.assertRaises(ValueError):G.parse(RawOutput(json.dumps(dict(units=[valid_row(u)])),finish_reason='length'),[u])

    def test_duplicate_unit_never_overwrites(self):
        u=fixture();r=valid_row(u)
        accepted,diag=G.parse(RawOutput(json.dumps(dict(units=[r,r]))),[u])
        self.assertEqual(accepted,[]);self.assertTrue(all(d['status']=='rejected' for d in diag))

    def test_legacy_omission_not_upgraded_to_explicit_unknown(self):
        u=fixture();row=dict(unit_id=u['unit_id'],topics=[],conditions=[])
        i=G.legacy_row(row,u);self.assertEqual(i['row']['unknown_fields'],[])
        self.assertEqual(set(i['legacy_undeclared_fields']),set(G.FIELDS))

    def test_invalid_collection_types_are_diagnosed(self):
        u=fixture();r=valid_row(u);r['conditions']=None
        self.assertTrue(G.inspect_row(r,u)['errors'])

    def test_unhashable_unknown_entry_is_rejected_without_crashing(self):
        u=fixture();r=valid_row(u);r['unknown_fields'].append({'field':'age'})
        self.assertTrue(G.inspect_row(r,u)['errors'])

    def test_lexical_normalization_does_not_hide_raw_schema_failure(self):
        u=fixture();r=valid_row(u);r['conditions']['setting']['value']='hospitalised'
        i=G.inspect_row(r,u)
        self.assertFalse(i['raw_schema_valid']);self.assertTrue(i['normalized_schema_valid'])

    def test_json_duplicate_field_is_rejected(self):
        u=fixture();text=json.dumps(dict(units=[valid_row(u)])).replace('"conditions":', '"conditions":{},"conditions":',1)
        with self.assertRaises(ValueError):G.parse(RawOutput(text),[u])

    def test_wrong_risk_claim_not_inferred_from_cancer(self):
        u=fixture();r=valid_row(u);r['conditions']['risk_status']={'value':'with_risk','refs':['C1']}
        r['unknown_fields'].remove('risk_status')
        i=G.inspect_row(r,u);self.assertTrue(any(e['field']=='risk_status' and e['category']=='evidence' for e in i['errors']))

    def test_risk_of_severe_disease_is_not_current_severity(self):
        u=fixture(scope='Asymptomatic patients without risk factors for severe or critical COVID-19')
        r=valid_row(u);r['conditions']={'clinical_severity':dict(value='severe_or_critical',refs=['C1'])}
        r['unknown_fields']=[f for f in G.FIELDS if f!='clinical_severity']
        self.assertIn('risk_of_severity_is_not_current_severity',[e['code'] for e in G.inspect_row(r,u)['errors']])

    @unittest.skipUnless(Q.OLD.exists(),'local saved historical raw responses not installed')
    def test_real_saved_responses_counts_and_no_false_rescue(self):
        records,units,calls=Q.replay()
        self.assertEqual(len(records),106)
        failed=[r for r in records if r['old_status'] in ('rejected','needs_review_not_automatically_grouped')]
        self.assertEqual(len(failed),44);self.assertEqual(sum(r['replay_acceptance'] for r in failed),0)
        self.assertEqual(sum(r['primary']=='truncated' for r in records),32)
        self.assertEqual(sum(r['primary']=='timeout' for r in records),8)
        selected=Q.select_units(units,records)
        self.assertEqual(len({r['equivalence_id'] for r in selected}),8)


if __name__=='__main__':unittest.main()
