"""纯文本Benchmark共用准备：原题/标签分离，句界切块，保留原文位置；不加载模型。"""
from __future__ import annotations

from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from medical_conflict_rag.contracts import IdentityError
from medical_conflict_rag.data import fingerprint, _write_rows, _write_json
from medical_conflict_rag.paths import resolve_data_path, verify_recorded_input

# 复用本工程已经检查过的句界/长句回退逻辑，不执行上游代码。
ENTRY = ROOT / 'experiments/03_benchmark/tempomed/prepare_tempomed_context.py'
SPEC = importlib.util.spec_from_file_location('shared_text_chunker', ENTRY)
CHUNKS = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(CHUNKS)


def components(question_documents):
    """只按共享原始来源连通；不创建train/dev/test。"""
    parent = {q: q for q in question_documents}
    def find(q):
        while parent[q] != q:
            parent[q] = parent[parent[q]]; q = parent[q]
        return q
    owner = {}
    for q, docs in question_documents.items():
        for doc in docs:
            if doc in owner: parent[find(q)] = find(owner[doc])
            else: owner[doc] = q
    groups = {}
    for q in parent: groups.setdefault(find(q), []).append(q)
    result = {}
    for members in groups.values():
        key = hashlib.sha256(json.dumps(sorted(members)).encode()).hexdigest()[:16]
        for q in members: result[q] = 'source_component:' + key
    return result


def make_chunker():
    from tokenizers import Tokenizer
    import pysbd
    local = tomllib.loads((ROOT / 'configs/local.toml').read_text())['models']['bge_m3']
    tokenizer_path = (ROOT / local).resolve() / 'tokenizer.json'
    chunker = CHUNKS.Chunker(Tokenizer.from_file(str(tokenizer_path)),
        pysbd.Segmenter(language='en', clean=False, char_span=True),
        {'max_tokens_with_special': 512, 'heading_budget_tokens': 96,
         'overlap_sentence_budget_tokens': 64})
    return chunker, tokenizer_path


def document_chunks(doc, dataset, view, chunker):
    """只有原生title/content；不从模型生成章节、日期、临床条件或冲突标签。"""
    doc_id, title, content = doc['document_id'], doc.get('title') or '', doc['content']
    if not content.strip(): raise IdentityError('来源正文为空：' + doc_id)
    body = {'passage_id': doc_id + '#content', 'type': 'paragraph', 'text': content}
    heading = {'passage_id': doc_id + '#title', 'type': 'front', 'text': title}
    prefix = ([CHUNKS.passage_piece(heading, role='heading')]
              if title.strip() and chunker.tokens(title) <= 96 else [])
    units = chunker.units(body, prefix)
    items = chunker.pack(units, prefix)
    coverage, rows = [], []
    for item in items:
        text, source_map = CHUNKS.render_maps(item['pieces'])
        for span in source_map:
            origin = span['origin']
            if origin is None: continue
            field = 'content' if origin['passage_id'] == body['passage_id'] else 'title'
            a, z = origin['char_start'], origin['char_end']
            if doc.get(field, '')[a:z] != text[span['render_start']:span['render_end']]:
                raise IdentityError('块与原文字段位置不一致')
            span['origin'] = {'field': field, 'char_start': a, 'char_end': z}
            if field == 'content': coverage.append((a, z))
        if chunker.tokens(text) > 512: raise IdentityError('块超过512 BGE token')
        identity = json.dumps([dataset, view, doc_id, doc['source_locator'], source_map, text],
                              ensure_ascii=False, sort_keys=True)
        cid = doc_id + ':chunk:' + hashlib.sha256(identity.encode()).hexdigest()
        rows.append({'candidate_id': cid, 'text': text, 'embedding_text': text,
            'source': {'document_id': doc_id, 'version': None, 'date': doc.get('published_at'),
                       'dataset': dataset + ':' + view, 'section_path': [title] if title else []},
            'structure_refs': {'source_locator': doc['source_locator'], 'source_map': source_map,
                'source_url': doc.get('source_url'), 'captured_at': doc.get('captured_at'),
                'effective_at': None, 'applicable_population': None, 'knowledge_change_types': None,
                'version_relations': None, 'flags': item['flags'],
                'bge_tokens_with_special': chunker.tokens(text)}})
    if not CHUNKS.intervals_cover(content, coverage):
        raise IdentityError('切块没有覆盖完整原文：' + doc_id)
    return rows


def prepare(dataset, revision, view, questions, documents, labels, source_paths, output, *, notes, entry):
    output = resolve_data_path(output, ROOT); output.relative_to(ROOT / 'artifacts/data/derived')
    if output.exists(): raise FileExistsError('派生目录已存在；不能覆盖，请用--check或新版本')
    qids = [q['question_id'] for q in questions]
    if len(qids) != len(set(qids)) or set(qids) != {l['question_id'] for l in labels}:
        raise IdentityError('问题/标签ID丢失或重复')
    if any(set(q) != {'question_id', 'question', 'language'} for q in questions):
        raise IdentityError('模型问题输入只能包含ID、原问题和语言')
    docids = [d['document_id'] for d in documents]
    if len(docids) != len(set(docids)): raise IdentityError('重复来源身份，不能按正文相似合并')
    chunker, tokenizer_path = make_chunker()
    tracked = list(dict.fromkeys([*source_paths, entry, Path(__file__), ENTRY,
        ENTRY.with_name('prepare_tempomed.py'), tokenizer_path]))
    before = {str(p.relative_to(ROOT)): fingerprint(p) for p in tracked}
    output.mkdir(parents=True)
    (output / 'inputs').mkdir(); (output / 'evaluation').mkdir()
    counts, flags = Counter(), Counter()
    corpus_path = output / 'inputs/corpus.jsonl'
    with corpus_path.open('x') as stream:
        for doc in documents:
            rows = document_chunks(doc, dataset, view, chunker)
            for row in rows:
                flags.update(row['structure_refs']['flags'])
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            counts['chunks'] += len(rows)
    _write_rows(output / 'inputs/questions.jsonl', questions)
    _write_rows(output / 'evaluation/labels.jsonl', labels)
    if any(fingerprint(ROOT / rel) != value for rel, value in before.items()):
        raise IdentityError('准备期间原始输入或实现变化')
    files = ['inputs/questions.jsonl', 'inputs/corpus.jsonl', 'evaluation/labels.jsonl']
    manifest = {'schema': 'text_evidence_preparation_candidate_v1', 'dataset': dataset,
        'revision': revision, 'view': view, 'inputs': before,
        'outputs': {rel: fingerprint(output / rel) for rel in files},
        'counts': {'questions': len(questions), 'unique_question_texts': len({q['question'] for q in questions}),
                   'documents': len(documents), 'unique_document_texts': len({d['content'] for d in documents}),
                   **counts}, 'label_counts': dict(Counter(l['answer_as_released'] for l in labels)),
        'chunking': {'max_bge_tokens_with_special': 512, 'native_title_budget': 96,
                     'complete_previous_sentence_overlap_budget': 64, 'flags': dict(flags),
                     'all_content_characters_covered': True, 'native_structured_sections_available': False},
        'notes': notes, 'split_created': False, 'clinical_labels_created': False,
        'ready_for_model_inference': False, 'task_adapter_and_protocol_require_review': True,
        'gpu_used': False, 'model_weights_loaded': False, 'embeddings_computed': False}
    _write_json(output / 'manifest.json', manifest)
    print(dataset, view, manifest['counts'], 'labels=', manifest['label_counts'], 'flags=', dict(flags))


def check(output):
    output = resolve_data_path(output, ROOT); output.relative_to(ROOT / 'artifacts/data/derived')
    manifest = json.loads((output / 'manifest.json').read_text())
    for rel, expected in manifest['inputs'].items():
        verify_recorded_input(rel, expected, ROOT)
    for rel, expected in manifest['outputs'].items():
        if fingerprint(output / rel) != expected: raise IdentityError('派生文件变化：' + rel)
    print('CPU文件检查通过：', manifest['dataset'], manifest['view'], manifest['counts'])
