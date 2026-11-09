"""Nonstandard source-format boundaries; synthetic data, no network or models."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

ENTRY=Path(__file__).resolve().parents[2]/'experiments/03_benchmark/common/audit_evidence_benchmarks.py'
SPEC=importlib.util.spec_from_file_location('evidence_benchmark_eda',ENTRY)
MODULE=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class EvidenceBenchmarkFormatTests(unittest.TestCase):
    def decode(self,text):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'fixture.jsonl'
            path.write_text(text)
            before=path.read_bytes()
            result=MODULE.sequence_json(path)
            self.assertEqual(path.read_bytes(),before)
            return result

    def test_pretty_records_keep_original_noncontinuous_ids(self):
        records=[{'idx':98,'Question':'first'},{'idx':100,'Question':'second'}]
        text='\n\n'.join(json.dumps(r,indent=2) for r in records)
        self.assertEqual(self.decode(text),records)

    def test_unicode_and_blank_lines_inside_string_are_not_record_boundaries(self):
        record={'text':'before\u2028after\n\ninside'}
        self.assertEqual(self.decode(json.dumps(record,ensure_ascii=False)),[record])

    def test_invalid_trailing_content_is_not_silently_dropped(self):
        with self.assertRaises(json.JSONDecodeError):
            self.decode('{"idx":1}\nnot-json')

    def test_array_container_cannot_be_mistaken_for_object_sequence(self):
        with self.assertRaises(ValueError):
            self.decode('[{"idx":1}]')


def load_preparer(name, relative):
    spec = importlib.util.spec_from_file_location(name, ENTRY.parents[3] / relative)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


class EvidencePreparationTests(unittest.TestCase):
    def test_review_and_shared_document_groups_are_transitive_without_split(self):
        m = load_preparer('plain_preparation_fixture', 'experiments/03_benchmark/common/prepare_text_evidence.py')
        groups = m.components({'q1': ['review:1','doc:a'], 'q2': ['review:1','doc:b'],
                               'q3': ['review:2','doc:b'], 'q4': ['review:3','doc:c']})
        self.assertEqual(groups['q1'], groups['q3'])
        self.assertNotEqual(groups['q1'], groups['q4'])

    def test_plain_chunks_keep_unicode_origins_and_distinct_source_identity(self):
        import re
        m = load_preparer('plain_chunk_fixture', 'experiments/03_benchmark/common/prepare_text_evidence.py')
        class Tokenizer:
            def num_special_tokens_to_add(self, pair): return 2
            def encode(self, text, add_special_tokens=True):
                return SimpleNamespace(ids=list(range(len(text)+(2 if add_special_tokens else 0))),
                    offsets=[(i,i+1) for i in range(len(text))])
        class Segmenter:
            def segment(self, text):
                return [SimpleNamespace(start=s.start(),end=s.end(),sent=s[0])
                    for s in re.finditer(r'.+?(?:[.!?](?:\s+|$)|$)',text,re.S) if s[0]]
        chunker = m.CHUNKS.Chunker(Tokenizer(), Segmenter(),
            {'max_tokens_with_special':160,'heading_budget_tokens':32,'overlap_sentence_budget_tokens':24})
        text = ('If condition α applies: use treatment A. Otherwise retain option B.\n\n') * 12
        doc = {'document_id':'pubmed:1','title':'Native title','content':text,
               'source_locator':{'format':'fixture'},'published_at':None}
        rows = m.document_chunks(doc, 'fixture', 'fulltext', chunker)
        other = m.document_chunks({**doc,'document_id':'pubmed:2'}, 'fixture', 'fulltext', chunker)
        self.assertGreater(len(rows),1)
        self.assertTrue(set(r['candidate_id'] for r in rows).isdisjoint(r['candidate_id'] for r in other))
        intervals=[]
        for row in rows:
            self.assertIsNone(row['source']['date']); self.assertIsNone(row['source']['version'])
            for span in row['structure_refs']['source_map']:
                origin=span['origin']
                if origin is None:continue
                a,z=origin['char_start'],origin['char_end']
                self.assertEqual(row['text'][span['render_start']:span['render_end']],doc[origin['field']][a:z])
                if origin['field']=='content':intervals.append((a,z))
        self.assertTrue(m.CHUNKS.intervals_cover(text,intervals))

    def test_medevidence_projection_keeps_gold_and_membership_outside_documents(self):
        m = load_preparer('med_projection_fixture', 'experiments/03_benchmark/medevidence/prepare.py')
        raw = {'question_id':7,'question':'Original question?','answer':'no difference',
            'original_review':'99','review_year':2020,'evidence_certainty':'low',
            'source_concordance':'mixed','fulltext_required':'yes','medical_specialty':'fixture',
            'relevant_sources':['12'],'sources':{'12':{'article_id':'12','content':'Original evidence.',
                                                     'title':'Study','date':'2019-01-01'}}}
        qs,ds,ls=m.project([raw],'fulltext')
        self.assertEqual(set(qs[0]),{'question_id','question','language'})
        self.assertEqual(ls[0]['answer_as_released'],'no difference')
        self.assertFalse({'answer','evidence_certainty','source_concordance','relevant_sources','question_id'} & set(ds[0]))
        self.assertNotIn('raw_question_id',ds[0]['source_locator'])

    def test_web_sentence_boundary_mismatch_keeps_exact_text_with_explicit_flag(self):
        m = load_preparer('health_boundary_fixture', 'experiments/03_benchmark/healthcontradict/prepare.py')
        class Tokenizer:
            def num_special_tokens_to_add(self, pair):return 2
            def encode(self,text,add_special_tokens=True):
                return SimpleNamespace(ids=list(range(len(text)+(2 if add_special_tokens else 0))),
                    offsets=[(i,i+1) for i in range(len(text))])
        class OverlappingSegmenter:
            def segment(self,text):
                return [SimpleNamespace(start=0,end=5,sent=text[:5]),
                        SimpleNamespace(start=4,end=len(text),sent=text[4:])]
        c = m.WebTextChunker(Tokenizer(),OverlappingSegmenter(),
            {'max_tokens_with_special':160,'heading_budget_tokens':32,'overlap_sentence_budget_tokens':24})
        doc={'document_id':'web:1','title':'','content':'Original text... '*40,'source_locator':{'format':'fixture'}}
        rows=m.shared.document_chunks(doc,'fixture','web',c)
        spans=[]
        for row in rows:
            self.assertIn('web_sentence_boundary_fallback_needs_review',row['structure_refs']['flags'])
            for span in row['structure_refs']['source_map']:
                if span['origin'] and span['origin']['field']=='content':
                    a,z=span['origin']['char_start'],span['origin']['char_end'];spans.append((a,z))
                    self.assertEqual(row['text'][span['render_start']:span['render_end']],doc['content'][a:z])
        self.assertTrue(m.shared.CHUNKS.intervals_cover(doc['content'],spans))


if __name__=='__main__':
    unittest.main()
