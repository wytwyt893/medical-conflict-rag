from importlib import import_module
import copy
import json
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
T = import_module('experiments.02_research.07_treerag_reproduction.tree_index')
R = import_module('experiments.02_research.07_treerag_reproduction.retrieve')
G = import_module('experiments.02_research.08_medgraphrag_reproduction.source_ledger')
from medical_conflict_rag.contracts import Candidate, SourceRef, IdentityError, RetrievalHit
from medical_conflict_rag.contracts import RawOutput, OutputFormatError
P = import_module('experiments.02_research.07_treerag_reproduction.pilot')
A = import_module('experiments.02_research.07_treerag_reproduction.content_audit')


def candidate(cid, path=('Title', 'Section'), doc='doc1', version=None):
    return Candidate(cid, 'Original evidence ' + cid, SourceRef(doc, version=version, section_path=path))


class TreeTest(unittest.TestCase):
    def setUp(self):
        self.c = (candidate('a'), candidate('b'), candidate('c', ('Title', 'Other')))
        self.t = T.TreeIndex.native(self.c)

    def test_full_coverage_and_unchanged_intent0(self):
        ids, _ = self.t.expand(['b'], intent=False)
        self.assertEqual(ids, ('b',)); self.assertEqual(len(self.t.leaf_by_chunk), 3)

    def test_intent1_uses_direct_parent_not_whole_document(self):
        self.assertEqual(self.t.expand(['b'], intent=True)[0], ('a', 'b'))

    def test_overlapping_seeds_dedup(self):
        self.assertEqual(self.t.expand(['b', 'a'], intent=True)[0], ('a', 'b'))

    def test_unknown_duplicate_seed_and_budget_fail(self):
        for ids in [['missing'], ['a', 'a']]:
            with self.assertRaises(IdentityError): self.t.expand(ids, intent=True)
        with self.assertRaises(IdentityError): self.t.expand(['a'], intent=True, max_expanded=1)

    def test_equal_titles_in_different_occurrences_are_not_merged(self):
        c = self.c + (candidate('d'),)
        t = T.TreeIndex.native(c)
        a, d = [t.nodes[t.leaf_by_chunk[x]]['parent_id'] for x in ['a', 'd']]
        self.assertNotEqual(a, d)

    def test_source_versions_have_independent_roots(self):
        t = T.TreeIndex.native((candidate('a', version='old'), candidate('b', version='new')))
        self.assertEqual(sum(n['kind']=='root' for n in t.nodes.values()), 2)

    def test_bad_source_or_cycle_rejected(self):
        nodes = copy.deepcopy(list(self.t.nodes.values()))
        nodes[-1]['source_key'][0] = 'wrong'
        with self.assertRaises(IdentityError): T.TreeIndex(self.c, nodes)
        nodes = copy.deepcopy(list(self.t.nodes.values()))
        root = next(n for n in nodes if n['kind']=='root'); root['parent_id'] = nodes[-1]['node_id']
        with self.assertRaises(IdentityError): T.TreeIndex(self.c, nodes)

    def test_grouping_preserves_coverage_but_rejects_drops_and_reorders(self):
        parent = self.t.nodes[self.t.leaf_by_chunk['a']]['parent_id']
        req = self.t.grouping_request(parent)
        for positions in ([1], [2,1], [1,1], [1,3], [True,2]):
            with self.assertRaises(IdentityError):
                self.t.grouped(req, {'groups':[dict(title='Generated', positions=positions)]})
        result = self.t.grouped(req, {'groups':[dict(title='New group', positions=[1,2])]})
        self.assertEqual(result.candidates['a'], self.c[0])
        self.assertEqual(result.expand(['a'], intent=True)[0], ('a','b'))
        self.assertEqual(result.index_text('a'), 'New group\n'+self.c[0].text)
        self.assertEqual(self.t.index_text('a'), self.c[0].text)

    def test_changed_grouping_input_rejected(self):
        parent = self.t.nodes[self.t.leaf_by_chunk['a']]['parent_id']; req = self.t.grouping_request(parent)
        req['chunks'][0]['text'] = 'rewritten'
        with self.assertRaises(IdentityError): self.t.grouped(req, {'groups':[]})

    def test_grouping_prompt_uses_shared_schema_and_only_supplied_originals(self):
        parent=self.t.nodes[self.t.leaf_by_chunk['a']]['parent_id']
        request=self.t.grouping_request(parent); messages=T.grouping_messages(request)
        payload=json.loads(messages[1]['content'])
        self.assertEqual(payload['chunks'],request['chunks'])
        self.assertIn(json.dumps(T.GROUP_SCHEMA),messages[0]['content'])
        self.assertEqual(set(payload),{'source_key','chunks','expected_positions','final_check'})
        self.assertEqual(payload['expected_positions'],[1,2])
        self.assertIn('ordered partition',messages[0]['content'])
        self.assertIn('[1, 2]',payload['final_check'])
        bad=copy.deepcopy(request);bad['output_schema']={}
        with self.assertRaises(IdentityError): T.grouping_messages(bad)

    def test_intent_is_strict_boolean_not_sufficiency_or_string(self):
        self.assertIs(T.parse_intent(RawOutput('{"expand":true}')),True)
        self.assertIs(T.parse_intent(RawOutput('{"expand":false}')),False)
        for text in ('{"expand":"true"}','{"sufficient":true}','{"expand":true,"reason":"x"}',
                     '{"expand":true,"expand":false}'):
            with self.assertRaises((ValueError,OutputFormatError)): T.parse_intent(RawOutput(text))
        with self.assertRaises(OutputFormatError): T.parse_intent(RawOutput('{"expand":true}','length'))
        query='Full original question/options\nGap requirement retained'
        self.assertEqual(T.intent_messages(query)[1]['content'],query)

    def test_fake_backend_grouping_then_dense_index_preserves_canonical_candidates(self):
        import numpy as np
        from medical_conflict_rag.retrieval import DenseIndex,DenseRetriever,EncoderSpec
        parent=self.t.nodes[self.t.leaf_by_chunk['a']]['parent_id']
        req=self.t.grouping_request(parent);events=[]
        jobs=[dict(job='group_fixture',kind='grouping',request=req,messages=T.grouping_messages(req))]
        class FakeBackend:
            def generate(inner,messages,**kw):
                return RawOutput(json.dumps(dict(groups=[dict(title='TEST_FIXTURE_TITLE',positions=[1,2])])))
        tree=P.apply_grouping(self.t,jobs,FakeBackend(),None,events.append)
        class FakeEncoder:
            spec=EncoderSpec('fixture_only','fixture_revision','0'*64,2,8192,'float32',True)
            def encode(inner,texts):return np.array([[1.,0.] for _ in texts],dtype=np.float32)
        items=P.index_items(tree)
        self.assertEqual(items[0].candidate,self.c[0])
        self.assertEqual(items[0].embedding_text,'TEST_FIXTURE_TITLE\n'+self.c[0].text)
        index=DenseIndex.build(items,FakeEncoder());seeds=DenseRetriever(index,FakeEncoder(),top_k=1)
        rr=R.TreeRetriever(tree,seeds,lambda _:True,
            lambda q,cs:[(c.candidate_id,float(i)) for i,c in enumerate(cs)],max_expanded=3)
        hits=rr.retrieve('fixture_query',1)
        self.assertEqual([h.candidate.candidate_id for h in hits],['b','a'])
        self.assertEqual(tree.candidates['a'],self.c[0]);self.assertTrue(events[-1]['accepted'])
        self.assertEqual(self.t.index_text('a'),self.c[0].text)

    def test_bad_grouping_never_falls_back_to_native_tree(self):
        parent=self.t.nodes[self.t.leaf_by_chunk['a']]['parent_id'];req=self.t.grouping_request(parent)
        jobs=[dict(job='bad',kind='grouping',request=req,messages=T.grouping_messages(req))]
        class Backend:
            def generate(inner,*a,**k):return RawOutput('{"groups":[{"title":"bad","positions":[1]}]}')
        events=[]
        with self.assertRaises(OutputFormatError): P.apply_grouping(self.t,jobs,Backend(),None,events.append)
        self.assertFalse(events[-1]['accepted'])

    def test_nonconsecutive_real_failure_pattern_reports_without_repair(self):
        cs=tuple(candidate(str(i)) for i in range(26));tree=T.TreeIndex.native(cs)
        parent=tree.nodes[tree.leaf_by_chunk['0']]['parent_id'];req=tree.grouping_request(parent)
        # Shape of the actual rejected 26-chunk output; titles deliberately synthetic.
        output=dict(groups=[dict(title='fixture_A',positions=[2,3,5,6,14,15,16,17,18,19,20,21,22,23]),
            dict(title='fixture_B',positions=[4,10,13,24,25,26]),dict(title='fixture_C',positions=[1,4])])
        original=copy.deepcopy(output)
        diagnostic=T.grouping_position_diagnostics(req,output)
        self.assertEqual(diagnostic['missing_positions'],[7,8,9,11,12])
        self.assertEqual(diagnostic['repeated_positions'],[4])
        self.assertFalse(diagnostic['original_order_preserved'])
        with self.assertRaisesRegex(IdentityError,'missing_positions'):tree.grouped(req,output)
        self.assertEqual(output,original)
        self.assertEqual(len(tree.leaf_by_chunk),26)

    def test_partition_rejects_topic_reordering_even_with_full_unique_coverage(self):
        cs=tuple(candidate(str(i)) for i in range(4));tree=T.TreeIndex.native(cs)
        parent=tree.nodes[tree.leaf_by_chunk['0']]['parent_id'];req=tree.grouping_request(parent)
        invalid=dict(groups=[dict(title='A',positions=[1,3]),dict(title='B',positions=[2,4])])
        with self.assertRaises(IdentityError):tree.grouped(req,invalid)
        valid=dict(groups=[dict(title='A',positions=[1]),dict(title='B',positions=[2]),
            dict(title='A continued',positions=[3,4])])
        result=tree.grouped(req,valid)
        self.assertEqual(result.leaf_descendants(next(n['node_id'] for n in result.nodes.values()
            if n['kind']=='root')),['0','1','2','3'])
        self.assertEqual([result.candidates[str(i)] for i in range(4)],list(cs))

    def test_boundary_prompt_uses_shared_schema_and_original_chunks(self):
        parent=self.t.nodes[self.t.leaf_by_chunk['a']]['parent_id'];req=self.t.grouping_request(parent)
        messages=T.boundary_grouping_messages(req);payload=json.loads(messages[1]['content'])
        self.assertEqual(payload['chunks'],req['chunks'])
        self.assertEqual(payload['source_key'],req['source_key'])
        self.assertEqual(payload['total_chunks'],2)
        self.assertIn(json.dumps(T.grouping_boundary_schema(2)),messages[0]['content'])
        self.assertIn('last end_position must be 2',payload['final_check'])
        self.assertNotIn('question',payload)

    def test_explicit_boundaries_expand_to_exactly_once_original_order(self):
        cs=tuple(candidate(str(i)) for i in range(26));tree=T.TreeIndex.native(cs)
        parent=tree.nodes[tree.leaf_by_chunk['0']]['parent_id'];req=tree.grouping_request(parent)
        output=dict(groups=[dict(title='fixture_A',end_position=6),
            dict(title='fixture_B',end_position=15),dict(title='fixture_C',end_position=26)])
        original=copy.deepcopy(output);normalized=T.boundary_groups_to_positions(req,output)
        self.assertEqual([g['positions'] for g in normalized['groups']],
            [list(range(1,7)),list(range(7,16)),list(range(16,27))])
        result=tree.grouped(req,normalized)
        self.assertEqual(result.candidates,tree.candidates)
        self.assertEqual(output,original)
        self.assertEqual(len(result.leaf_by_chunk),26)

    def test_invalid_boundaries_are_never_sorted_clamped_or_completed(self):
        cs=tuple(candidate(str(i)) for i in range(26));tree=T.TreeIndex.native(cs)
        parent=tree.nodes[tree.leaf_by_chunk['0']]['parent_id'];req=tree.grouping_request(parent)
        for ends in ([],[0,26],[27],[6,15],[6,6,26],[15,6,26],[26,26,26,26],
                     [True,26],['6',26],[6.0,26],[-1,26]):
            with self.subTest(ends=ends):
                output=dict(groups=[dict(title='fixture',end_position=e) for e in ends])
                original=copy.deepcopy(output)
                with self.assertRaises(IdentityError):T.boundary_groups_to_positions(req,output)
                self.assertEqual(output,original)

    def test_boundary_output_cannot_reuse_old_overlapping_positions(self):
        parent=self.t.nodes[self.t.leaf_by_chunk['a']]['parent_id'];req=self.t.grouping_request(parent)
        for group in (dict(title='x',positions=[1,2]),dict(end_position=2),
                      dict(title=' ',end_position=2),dict(title='x',end_position=2,start_position=1)):
            with self.assertRaises(IdentityError):T.boundary_groups_to_positions(req,dict(groups=[group]))

    def test_boundary_backend_uses_cpu_mapping_and_original_tree_validator(self):
        parent=self.t.nodes[self.t.leaf_by_chunk['a']]['parent_id'];req=self.t.grouping_request(parent)
        jobs=[dict(job='boundary_fixture',kind='grouping',grouping_protocol='boundaries_v1',
            request=req,messages=T.boundary_grouping_messages(req))]
        class Backend:
            def generate(inner,*a,**k):
                return RawOutput('{"groups":[{"title":"fixture_A","end_position":1},'
                    '{"title":"fixture_B","end_position":2}]}')
        events=[];result=P.apply_grouping(self.t,jobs,Backend(),None,events.append)
        self.assertEqual(result.candidates,self.t.candidates)
        self.assertEqual(events[-1]['cpu_grouping_positions']['groups'][1]['positions'],[2])
        self.assertEqual(events[-1]['grouping_protocol'],'boundaries_v1')

    def test_missing_or_truncated_boundary_does_not_fallback_or_complete(self):
        parent=self.t.nodes[self.t.leaf_by_chunk['a']]['parent_id'];req=self.t.grouping_request(parent)
        jobs=[dict(job='boundary_fixture',kind='grouping',grouping_protocol='boundaries_v1',
            request=req,messages=T.boundary_grouping_messages(req))]
        for output in (RawOutput('{"groups":[{"title":"fixture","end_position":1}]}'),
                       RawOutput('{"groups":[{"title":"fixture","end_position":2}]}','length'),
                       RawOutput('{"groups":[{"title":"fixture","end_position":1,"end_position":2}]}')):
            class Backend:
                def generate(inner,*a,**k):return output
            events=[]
            with self.assertRaises(OutputFormatError):P.apply_grouping(self.t,jobs,Backend(),None,events.append)
            self.assertFalse(events[-1]['accepted'])
        self.assertEqual(len(self.t.leaf_by_chunk),3)

    def test_reranker_pair_length_checked_before_model_execution(self):
        rr=object.__new__(P.LocalReranker)
        rr.batch_size=1;rr.max_length=5;rr.records=[]
        class Tokenizer:
            def __call__(inner,pairs,**kw):
                self.assertEqual(kw['truncation'],False)
                self.assertEqual(pairs,[('query',self.c[0].text)])
                return {'input_ids':[[0]*6]}
        rr.tokenizer=Tokenizer()
        # 不提供torch/model；若测长前加载或运行模型，本测试即失败。
        with self.assertRaises(OutputFormatError): rr('query',[self.c[0]])

    def test_single_leaf_and_group_node_expansion(self):
        parent = self.t.nodes[self.t.leaf_by_chunk['c']]['parent_id']
        self.assertEqual(self.t.expand(['c'], intent=True)[0], ('c',))
        self.assertEqual(self.t.expand([parent], intent=True)[0], ('c',))
        with self.assertRaises(IdentityError): self.t.expand([parent], intent=False)

    def test_retriever_top20_explicit_reranker_and_original_candidates(self):
        class Seeds:
            def retrieve(inner, query, turn): return (RetrievalHit(self.c[0], 1, .9),)
        rr = R.TreeRetriever(self.t, Seeds(), lambda _: True,
            lambda q, c: [(v.candidate_id, 1.) for v in reversed(c)], max_expanded=10, final_top_k=1)
        result = rr.retrieve('question with full Gap', 2)
        self.assertEqual(result[0].candidate, self.c[0]) # 同分回到原扩展顺序。
        self.assertEqual(rr.last_trace['query'], 'question with full Gap')
        self.assertEqual(rr.last_trace['final_score_kind'], 'reranker_only')
        rr.reranker = lambda q,c: [('a',1)]
        with self.assertRaises(IdentityError): rr.retrieve('q',1)

    def test_more_than20_expands_before_rerank(self):
        cs = tuple(candidate(str(i)) for i in range(25)); tree = T.TreeIndex.native(cs)
        self.assertEqual(len(tree.expand(['0'], intent=True)[0]), 25)

    def test_reranker_cannot_mutate_original_metadata(self):
        class Seeds:
            def retrieve(inner, query, turn): return (RetrievalHit(self.c[0],1),)
        def bad(query, candidates):
            candidates[0].structure_refs['unexpected'] = True
            return [(c.candidate_id,1.) for c in candidates]
        rr = R.TreeRetriever(self.t, Seeds(), lambda _:True, bad, max_expanded=10)
        with self.assertRaises(IdentityError): rr.retrieve('q',1)
        self.assertNotIn('unexpected',self.t.candidates['a'].structure_refs)


class ContentAuditTest(unittest.TestCase):
    def fixture(self):
        sha='0'*64;doc='pubmed:fixture';prefix=f'{doc}:sha:{sha}:p:0'
        spans=[]
        for start,end,node,slot,length in [(0,3,[0,0],'text',3),(3,9,[0,0,0],'text',6),(9,14,[0,0,0],'tail',5)]:
            spans.append(dict(render_start=start,render_end=end,role='table_cell',origin=dict(
                kind='xml_text',passage_id=prefix,node_path=node,slot=slot,char_start=0,char_end=length)))
        c=Candidate('fixture_chunk','In adults only',SourceRef(doc),dict(source_sha256=sha,source_map=spans))
        raw=[dict(text='',infons=dict(xml='<table><tr><td>In <b>adults</b> only</td></tr></table>'))]
        reader=A.OriginalSources();reader.passages=lambda _:((doc,sha),raw)
        return c,reader

    def test_xml_text_tail_and_exact_review_phrase_are_traceable(self):
        c,reader=self.fixture()
        self.assertEqual(reader.verify(c),3)
        q=A.evidence_quote(c,'adults')
        self.assertEqual(c.text[q['start']:q['end']],q['quote'])
        self.assertEqual(q['source_map'][0]['origin']['node_path'],[0,0,0])

    def test_changed_quote_or_cross_document_origin_is_rejected(self):
        c,reader=self.fixture()
        changed=Candidate(c.candidate_id,'In minors only',c.source,c.structure_refs)
        with self.assertRaises(IdentityError):reader.verify(changed)
        changed=copy.deepcopy(c);changed.structure_refs['source_map'][0]['origin']['passage_id']='pubmed:other:sha:0:p:0'
        with self.assertRaises(IdentityError):reader.verify(changed)
        with self.assertRaises(ValueError):A.evidence_quote(c,'invented')

    def test_original_duplicate_table_detection_keeps_source_identities(self):
        reader=A.OriginalSources();key=('pubmed:fixture','0'*64)
        table=lambda offset:dict(offset=offset,infons=dict(file='t.xml',id='t',xml='<table/>'))
        reader.documents={key:[table(1),table(2)],('pubmed:other','0'*64):[table(3)],
            ('pubmed:fixture','1'*64):[table(4)]}
        reader.used_tables={(key,0),(key,1),(('pubmed:other','0'*64),0),(('pubmed:fixture','1'*64),0)}
        rows=reader.duplicate_table_records()
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['document_id'],'pubmed:fixture')
        self.assertEqual([x['passage_number'] for x in rows[0]['occurrences']],[0,1])
        self.assertFalse(rows[0]['data_deleted'])


class GraphTest(unittest.TestCase):
    def setUp(self):
        self.c = (candidate('a'), candidate('b', doc='doc2', version='v2'))
        self.units = [dict(unit_id='g1', kind='graph_description', text='Generated graph description',
            supports=[dict(chunk_id=c.candidate_id, start=0, end=len(c.text), quote=c.text) for c in self.c])]

    def test_graph_description_recovers_real_originals(self):
        ledger = G.GraphSourceLedger(self.c, self.units, revision='fixture_only')
        hits, trace = ledger.recover([G.S.UnitHit('g1',1,.8)], max_expanded=2)
        self.assertEqual([h.candidate.text for h in hits], [c.text for c in self.c])
        self.assertEqual([h.candidate.source for h in hits], [c.source for c in self.c])
        self.assertEqual(trace['clinical_support_verified'], False)

    def test_unmapped_unit_and_over_budget_rejected(self):
        ledger = G.GraphSourceLedger(self.c, self.units, revision='fixture_only')
        for hit, budget in [(G.S.UnitHit('bad',1),2),(G.S.UnitHit('g1',1),1)]:
            with self.assertRaises(IdentityError): ledger.recover([hit], max_expanded=budget)

    def test_fake_quote_id_offset_and_generated_original_rejected(self):
        for field, value in [('quote','invented'),('chunk_id','no'),('start',-1)]:
            bad = copy.deepcopy(self.units); bad[0]['supports'][0][field] = value
            with self.assertRaises(IdentityError): G.GraphSourceLedger(self.c,bad,revision='fixture')
        bad = copy.deepcopy(self.units); bad[0]['kind'] = 'original_passage'
        with self.assertRaises(IdentityError): G.GraphSourceLedger(self.c,bad,revision='fixture')

    def test_graph_retriever_outputs_ranked_original_chunks(self):
        class Backend:
            def retrieve(self, query, turn): return [G.S.UnitHit('g1',1,.8)]
        rr = G.GraphRetriever(G.GraphSourceLedger(self.c,self.units,revision='fixture'), Backend(),
            lambda q,c:[(x.candidate_id,float(i)) for i,x in enumerate(c)], max_expanded=2)
        result = rr.retrieve('q', 1)
        self.assertEqual([h.candidate.candidate_id for h in result], ['b','a'])
        self.assertEqual([h.rank for h in result], [1,2])


if __name__ == '__main__': unittest.main()
