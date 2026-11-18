"""只读来源连接与逻辑冻结。根据完整记录身份匹配，不用近似答案寻找Trace。"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
from medical_conflict_rag.paths import resolve_data_path

DATASETS = ('tempomed', 'healthcontradict', 'medevidence')
COUNTS = dict(tempomed=721, healthcontradict=81, medevidence=284)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


class ReadOnlyStore:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.files = {}
        self.issues = []

    def path(self, value):
        return resolve_data_path(value, self.root)

    def relative(self, value):
        path = Path(value)
        return str(path.relative_to(self.root)) if path.is_relative_to(self.root) else str(path)

    def register(self, value, kind='source'):
        path = self.path(value)
        if not path.is_file():
            raise FileNotFoundError(path)
        stat = path.stat()
        key = self.relative(path)
        previous = self.files.get(key)
        signature = [stat.st_size, stat.st_mtime_ns]
        if previous and previous['stat'] != signature:
            raise ValueError('Source changed during audit: ' + key)
        self.files.setdefault(key, dict(path=key, bytes=stat.st_size, stat=signature, kinds=[]))
        if kind not in self.files[key]['kinds']:
            self.files[key]['kinds'].append(kind)
        return path

    def read(self, value, kind='manifest'):
        return json.loads(self.register(value, kind).read_text())

    def rows(self, value, *, tolerate_unfinished_tail=False, kind='source'):
        path = self.register(value, kind)
        with path.open('rb') as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    raise ValueError(f'Unexpected empty JSONL row {path}:{line_number}')
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if tolerate_unfinished_tail and not line.endswith(b'\n') and not stream.read(1):
                        self.issues.append(dict(kind='unused_incomplete_tail', path=self.relative(path), line=line_number))
                        break
                    raise
                yield row, dict(path=self.relative(path), line=line_number, row_sha256=digest(row))

    def fingerprints(self):
        records = []
        for key, record in sorted(self.files.items()):
            path = self.root / key
            self.register(path)
            h = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    h.update(chunk)
            self.register(path)
            records.append({**record, 'sha256': h.hexdigest()})
        return records


def keyed(rows):
    result = {}
    for row, ref in rows:
        qid = row['question_id']
        if not isinstance(qid, str) or not qid or qid in result:
            raise ValueError('Missing/duplicate question identity: ' + str(qid))
        result[qid] = (row, ref)
    return result


def load_data(store, cfg, dataset):
    base = store.path(cfg['data'][dataset])
    questions = keyed(store.rows(base / 'inputs/questions.jsonl', kind='questions'))
    labels = keyed(store.rows(base / 'evaluation/labels.jsonl', kind='offline_labels'))
    if dataset == 'tempomed':
        labels = {k:v for k,v in labels.items() if v[0]['variant'] == 'shuffle_1'}
        questions = {k:questions[k] for k in labels}
    if set(questions) != set(labels) or len(questions) != COUNTS[dataset]:
        raise ValueError('Question/label identity or count mismatch')
    for row, _ in questions.values():
        if set(row) != {'question_id', 'question', 'language'}:
            raise ValueError('Unexpected fields in model question input')
    corpus = {}
    for row, ref in store.rows(base / 'inputs/corpus.jsonl', kind='corpus'):
        key = row['candidate_id']
        if key in corpus:
            raise ValueError('Duplicate corpus chunk ID')
        corpus[key] = {**row, '_ref': ref}
    health = []
    if dataset == 'healthcontradict':
        paths = sorted((store.root / 'artifacts/data/raw/healthcontradict').glob('*/doc/doc-all-stance.csv'))
        if len(paths) != 1:
            raise ValueError('Health stance source is ambiguous')
        csv.field_size_limit(32 * 1024 * 1024)
        with store.register(paths[0], 'offline_source_proxy').open() as stream:
            health = [{k:row[k] for k in ('topic_id', 'doc_id', 'stance')} for row in csv.DictReader(stream)]
    targets, names, gold = {}, {}, {}
    pairs={};pair_documents=set()
    if dataset=='healthcontradict':
        pair_path=store.root/'artifacts/data/derived/healthcontradict/preparation_v1/evaluation/labels.jsonl'
        for pair,_ in store.rows(pair_path,kind='offline_source_proxy_pairs'):
            iid=pair['official_instance_id']
            if iid in pairs:raise ValueError('Duplicate official Health instance')
            docs,stances=pair['oracle_document_ids_as_released'],pair['document_stances_as_released']
            if len(docs)!=2 or len(stances)!=2:raise ValueError('Invalid Health pair schema')
            pairs[iid]=pair;pair_documents.update(docs)
        if len(pairs)!=920 or pair_documents!={c['source']['document_id'] for c in corpus.values()}:
            raise ValueError('Health 920-pair source scope differs from fixed corpus')
    for qid, (label, _) in labels.items():
        if dataset == 'tempomed':
            targets[qid] = {'pubmed:' + label['current_source_pmid']}
            names[qid] = label['official_idx']; gold[qid] = label['correct_display_option']
        elif dataset == 'medevidence':
            targets[qid] = set(label['relevant_document_ids'])
            names[qid] = label['official_question_id']; gold[qid] = label['answer_as_released']
        else:
            names[qid] = label['original_topic_id']; gold[qid] = label['answer_as_released']
            relevant=set()
            for iid in label['source_instance_ids']:
                pair=pairs[iid]
                if pair['original_topic_id']!=names[qid] or pair['answer_as_released']!=gold[qid]:
                    raise ValueError('Health pair/question/answer mapping error')
                relevant.update(doc for doc,stance in zip(pair['oracle_document_ids_as_released'],pair['document_stances_as_released']) if stance==gold[qid])
            targets[qid]=relevant
    store.read(base / 'manifest.json', 'data_manifest')
    scope=dict(corpus_chunks=len(corpus),corpus_documents=len({c['source']['document_id'] for c in corpus.values()}),
               source_proxy_scope='published current/relevant document associations')
    if dataset=='healthcontradict':
        rawdocs={r['doc_id'] for r in health}
        scope.update(source_proxy_scope='same-answer-stance documents from the official 920 pairs ONLY',
                     official_pairs=920,official_pair_documents=len(pair_documents),
                     broader_stance_pool_documents=len(rawdocs),outside_pair_pool_documents=len(rawdocs-pair_documents),
                     topics_with_broader_stance_targets=sum(bool({r['doc_id'] for r in health if int(r['topic_id'])==names[q] and r['stance']==gold[q]}-pair_documents) for q in labels))
    return dict(questions=questions, labels=labels, corpus=corpus, targets=targets, names=names, gold=gold,scope=scope)


def outcome(prediction, gold, dataset):
    answer = (prediction.get('answer') or {}).get('answer')
    if answer is None:
        return 'invalid'
    allowed = {'tempomed':set('ABCDE'), 'healthcontradict':{'yes','no'},
               'medevidence':{'higher','lower','no difference','uncertain effect','insufficient data'}}[dataset]
    if answer not in allowed:
        raise ValueError('Accepted answer is outside task schema')
    if dataset == 'tempomed' and answer == 'E':
        return 'abstain'
    return 'correct' if answer == gold else 'incorrect'


def choose_owners(store, predictions, folders):
    """完整预测行hash一致才连接，禁止只凭同答案/同题号猜测重跑来源。"""
    owners = defaultdict(list)
    for folder in folders:
        path = folder / 'predictions.jsonl'
        if not path.exists():
            continue
        for row, ref in store.rows(path, tolerate_unfinished_tail=True, kind='worker_predictions'):
            qid = row['question_id']
            if qid in predictions and digest(row) == predictions[qid][1]['row_sha256']:
                owners[qid].append(dict(folder=store.relative(folder), prediction=ref))
    if any(len(owners[qid]) != 1 for qid in predictions):
        bad = {qid:owners[qid] for qid in predictions if len(owners[qid]) != 1}
        raise ValueError('Ambiguous/unmapped prediction owners: ' + str(bad)[:2000])
    return {qid:rows[0] for qid, rows in owners.items()}


def load_baseline(store, cfg, dataset, group):
    spec = cfg[group][dataset]
    if group in {'G1','G2'}:
        roots = [store.path(x) for x in spec['roots']]
        folders = [p.parent for root in roots for p in sorted(root.glob('gpu*/predictions.jsonl'))]
        if 'final' in spec:
            predictions = keyed(store.rows(spec['final'], kind='final_full_predictions'))
        else:
            predictions = keyed(item for folder in folders for item in store.rows(folder/'predictions.jsonl', kind='worker_predictions'))
        metadata_roots = roots
    else:
        full = store.path(cfg['G3']['root'])
        manifest = store.read(full / 'manifest.json')
        continued = manifest.get('continued_predictions', {}).get(f'{dataset}:partner:lora:full', [])
        files = [store.path(x['path']) for x in continued]
        files += sorted((full / f'{dataset}/partner/lora/full').glob('gpu*/predictions.jsonl'))
        predictions = keyed(item for path in files for item in store.rows(path, kind='final_full_predictions'))
        metadata_roots = [store.path(x) for x in cfg['G3']['attempts']]
        folders = [p.parent for root in metadata_roots for p in sorted((root/f'{dataset}/partner/lora/full').glob('gpu*/predictions.jsonl'))]
    owners = choose_owners(store, predictions, folders)
    merge = {qid:dict(rule='original_full', original_prediction=ref) for qid, (_,ref) in predictions.items()}
    repair_folder = (store.path(spec['qa_repair']) if group=='G2' else
                     store.path(cfg['G3']['repair'])/'qa'/dataset if group=='G3' else None)
    if repair_folder:
        replacement = keyed(store.rows(repair_folder/'predictions.jsonl', kind='qa_repair_predictions'))
        for qid, (row, ref) in replacement.items():
            if qid not in predictions or predictions[qid][0].get('answer') is not None:
                raise ValueError('QA repair must replace a known invalid question only')
            predictions[qid] = row,ref
            merge[qid].update(rule='complete_qa_repair', replacement_prediction=ref)
            owners[qid] = dict(folder=store.relative(repair_folder), prediction=ref)
        metadata_roots.append(repair_folder)
    overrides = {}
    if group=='G2':
        for call, ref in store.rows(spec['answer_repair'], kind='answer_repair_calls'):
            if call['role'] != 'reasoner':
                continue
            qid = call['question_id']
            if qid not in predictions or predictions[qid][0].get('answer') is not None or qid in overrides:
                raise ValueError('Answer replay must replace a distinct invalid final answer only')
            if call['output_check']['valid'] is not True:
                raise ValueError('Invalid replay answer')
            row = deepcopy(predictions[qid][0])
            row['answer'] = call['output_check']['value']
            row['raw_output'] = call['raw']['text']
            # Original turns/evidence/stop retained in provenance; only final answer changes.
            predictions[qid] = row, predictions[qid][1]
            overrides[qid] = (call, ref)
            merge[qid].update(rule='answer_only_replay', answer_override=ref)
    return dict(predictions=predictions, owners=owners, merge=merge, overrides=overrides,
                metadata_roots=metadata_roots, expected=spec['expected'])


def collect_metadata(store, baseline):
    """从历史保存的manifest和代码快照取元数据；不把当前Git SHA冒充历史版本。"""
    manifests = {}
    for root in baseline['metadata_roots']:
        for parent in [root, *list(root.parents)[:6]]:
            if not parent.is_relative_to(store.root/'artifacts/runs'):
                break
            path = parent/'manifest.json'
            if path.exists() and store.relative(path) not in manifests:
                manifests[store.relative(path)] = store.read(path)
            for name in ('source_snapshot.tar.gz','source.tar.gz','full.toml','config.toml'):
                path = parent/name
                if path.exists():
                    store.register(path, 'historical_code_or_config')
    return manifests
