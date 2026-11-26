"""Route A full-corpus CPU checks and conservative row recovery. No model calls.

Only the exact three previously tested table header layouts are split into rows.
All other tables remain canonical Chunk fallbacks; original Chunks are never lost.
"""
from collections import Counter, defaultdict
from dataclasses import asdict
import argparse
import importlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
BASE = 'experiments.02_research.07_treerag_reproduction.'
C = importlib.import_module(BASE + 'tree04_parallel_v1.common')
T = importlib.import_module(BASE + 'tree_index')
FullSourceReader = importlib.import_module(BASE + 'tree04_full_v1.source_reader').FullSourceReader
S = importlib.import_module(BASE + 'qwen38_local.run_rows').S
CORPUS = ROOT / 'artifacts/data/derived/tempomed/context_v2/inputs/corpus.jsonl'
NATIVE = ROOT / 'artifacts/runs/02_research/07_treerag_reproduction/native_structure_20261120_01'
INDEX = ROOT / 'artifacts/indexes/tempomed_mcq_v1/bge_m3_bf16_20261106_01'
LABEL_RUN = ROOT / 'artifacts/runs/02_research/07_treerag_reproduction/qwen38_rows_20261124_03'


def tested_layout(headers, flags):
    if flags:
        return None
    treatment = 'C1: Population | C2: Intention | C3: Intervention | C4: SoR | C5: QoE | C6: References'
    tail = ' | C2: PICO question | C3: Recommendation | C4: Strength of recommendationa | C5: Overall certainty of the evidenceb | C6: References'
    if treatment in headers:
        return 'treatment'
    if any('C1: ' + first + tail in headers for first in ('A', 'C')):
        return 'pico_recommendation'
    return None


def candidate(row):
    from medical_conflict_rag.contracts import Candidate, SourceRef
    source = dict(row['source']); source['section_path'] = tuple(source['section_path'])
    if row['embedding_text'] != row['text']:
        raise ValueError('Canonical embedding text changed')
    return Candidate(row['candidate_id'], row['text'], SourceRef(**source), row['structure_refs'])


def run(output):
    started = time.monotonic()
    # Full corpus and existing native tree are immutable inputs, not new LLM assets.
    native = json.loads((NATIVE / 'manifest.json').read_text())
    if C.P.fingerprint(CORPUS) != {k: native['source'][k] for k in ('bytes', 'sha256')}:
        raise ValueError('Full canonical corpus changed')
    if C.P.fingerprint(NATIVE / 'nodes.jsonl') != native['nodes_file']:
        raise ValueError('Original chapter tree changed')
    output.mkdir(parents=True, exist_ok=False)
    by_doc = defaultdict(list); ids = []; items = []
    from medical_conflict_rag.data import CorpusItem
    from medical_conflict_rag.retrieval import _items_identity, _vectors
    for row in S.rows(CORPUS):
        c = candidate(row); ids.append(c.candidate_id); by_doc[c.source.document_id].append(c)
        items.append(CorpusItem(c, c.text))
    if len(ids) != 35906 or len(set(ids)) != 35906 or len(by_doc) != 557:
        raise ValueError('Full TempoMed scope changed')
    index = json.loads((INDEX / 'manifest.json').read_text())
    canonical_index_reusable = index['candidate_ids'] == ids and index['corpus_sha256'] == _items_identity(items)
    if C.P.fingerprint(INDEX / 'vectors.npy') != index['vector_file']:
        raise ValueError('BGE vector file changed')
    import numpy as np
    vectors = np.load(INDEX / 'vectors.npy', mmap_mode='r', allow_pickle=False)
    _vectors(vectors, len(ids), index['dimension'])
    if not canonical_index_reusable:
        raise ValueError('Existing BGE index cannot silently be rebound to different canonical inputs')
    del vectors, items
    leaf_ids, parents, tree_kinds = set(), {}, Counter()
    nodes = S.rows(NATIVE / 'nodes.jsonl')
    for node in nodes:
        tree_kinds[node['kind']] += 1; parents[node['node_id']] = node['parent_id']
        if node['kind'] == 'leaf':
            leaf_ids.add(node['chunk_id'])
    if leaf_ids != set(ids) or len(parents) != len(nodes):
        raise ValueError('Native tree lost or repeated a canonical Chunk')
    for key in parents:
        seen = set(); current = key
        while current is not None:
            if current in seen or current not in parents:
                raise ValueError('Native tree has a cycle or missing parent')
            seen.add(current); current = parents[current]
    reader = FullSourceReader(); kinds = Counter(); layouts = Counter(); fragments = 0
    row_count = 0; full_rows = set(); eligible_chunk_ids = set(); table_chunks = set(); table_count = 0
    (output / 'table_inventory.jsonl').touch(exist_ok=False)
    (output / 'row_units.jsonl').touch(exist_ok=False)
    for document_id, candidates in by_doc.items():
        for c in candidates:
            kinds[c.structure_refs['kind']] += 1
            fragments += reader.verify(c)
        tables = {}; eligible_pids = set()
        for c in candidates:
            if c.structure_refs['kind'] != 'table':
                continue
            table_chunks.add(c.candidate_id)
            for pid in c.structure_refs['primary_passage_ids']:
                if pid in tables:
                    continue
                _, passages = reader.passages(c); passage = passages[int(pid.rsplit(':', 1)[1])]
                try:
                    grid = C.U.CH.table_grid(dict(passage_id=pid, infons_as_released=passage['infons']))
                    headers = [C.U.CH.rendered(grid['rows'][i]) for i in grid['header_rows']]
                    layout = tested_layout(headers, grid['flags'])
                    record = dict(document_id=document_id, passage_id=pid, table_id=passage['infons'].get('id'),
                        tested_layout=layout, flags=grid['flags'], header_text=headers,
                        original_rows=len(grid['rows']), original_width=grid['width'],
                        action='recover_original_rows' if layout else 'keep_original_chunk_fallback')
                    if layout:
                        eligible_pids.add(pid)
                except ValueError as error:
                    record = dict(document_id=document_id, passage_id=pid, tested_layout=None,
                        action='keep_original_chunk_fallback', parse_error=str(error))
                tables[pid] = record
        layouts.update(r['tested_layout'] or 'unseen_or_unresolved_keep_chunk' for r in tables.values())
        table_count += len(tables)
        with (output / 'table_inventory.jsonl').open('a') as stream:
            for record in tables.values():
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        if eligible_pids:
            # Unknown layouts are never fed to the old, layout-specific row extractor.
            selected = [c for c in candidates if c.structure_refs['kind'] != 'table' or
                (len(c.structure_refs['primary_passage_ids']) == 1 and c.structure_refs['primary_passage_ids'][0] in eligible_pids)]
            recovered, _, _, _ = C.U.recover(selected, reader=reader)
            with (output / 'row_units.jsonl').open('a') as stream:
                for u in recovered:
                    if u['kind'] == 'table_recommendation' and u['extraction_status'] == 'supported':
                        stream.write(json.dumps(u, ensure_ascii=False) + '\n'); row_count += 1; full_rows.add(u['unit_id'])
                        eligible_chunk_ids.update(u['parent_chunk_ids'])
        reader.documents.clear(); reader.xml.clear(); reader.used_tables.clear()
        print('[document]', document_id, 'tables', len(tables), 'tested_layout', len(eligible_pids), 'supported_rows_so_far', row_count, flush=True)
    existing_sources = {r['unit_id']: r for r in S.rows(LABEL_RUN / 'unit_sources.jsonl')}
    missing_previous_rows = set(existing_sources) - full_rows
    if missing_previous_rows:
        raise ValueError('Previously validated T2 rows were lost in full-corpus preparation')
    result = dict(scope='TempoMed route A original-section adaptation, not semantic TreeRAG reproduction',
        corpus_chunks=35906, documents=557, kinds=dict(kinds), tree_nodes=dict(tree_kinds),
        original_fragments_verified=fragments, raw_files_verified=len(reader.files),
        primary_table_passages=table_count, table_layouts=dict(layouts),
        supported_original_rows=row_count, original_table_chunks_with_supported_rows=len(eligible_chunk_ids),
        original_table_chunk_fallbacks=len(table_chunks - eligible_chunk_ids),
        all_original_chunks_preserved=True, bge_full_index_reusable=canonical_index_reusable,
        bge_encoding=index['encoding'], new_bge_document_encodings_required_for_seed_index=0,
        existing_27b_label_rows=len(existing_sources), existing_labels_all_found_in_full_rows=True,
        labels_are_optional=True, unknown_or_missing_label_never_filters_chunk=True,
        qwen_paragraph_grouping=False, model_calls=0, GPU_calls=0, API_calls=0,
        local_source_id_fallbacks=reader.fallbacks,
        exact_source_files=reader.files, original_corpus=C.P.record(CORPUS),
        native_tree_manifest=C.P.record(NATIVE / 'manifest.json'), index_manifest=C.P.record(INDEX / 'manifest.json'),
        remaining_work=['choose and lock bounded structural expansion and rerank budget',
            'independent Tree runtime and CPU SetR contract check',
            'new GPU retrieval/QA Smoke approval, then full721 approval'],
        full_qa_ready=False, elapsed_seconds=time.monotonic() - started)
    S.write(output / 'readiness.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'exact_source_files'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if not a.output.resolve().is_relative_to(ROOT / 'artifacts/runs/02_research/07_treerag_reproduction'):
        p.error('Use an independent Tree result directory')
    run(a.output.resolve())
