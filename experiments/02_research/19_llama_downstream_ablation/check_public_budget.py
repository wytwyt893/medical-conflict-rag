"""Count actual Llama-template tokens on public source fixtures; no model inference."""
from __future__ import annotations

from collections import defaultdict
import argparse
import json
from pathlib import Path
import sys
import time

from download_model import ROOT, TARGET
from ports import measure_input
sys.path.insert(0, str(ROOT / 'experiments/03_benchmark/common'))
from prepare_s2g_partner import DATASETS, DiskCatalog, fingerprint, read_jsonl, write_json
from medical_conflict_rag.contracts import Evidence, RawOutput
from medical_conflict_rag.generation import GenerationConfig
from medical_conflict_rag.model_ports import QwenRoles
from medical_conflict_rag.pipeline import make_sentences


class CountOnlyBackend:
    model_weights_loaded = False
    gpu_used = False

    def __init__(self):
        self.requests = []

    def generate(self, messages, *, role, config):
        if role not in {'extractor', 'reasoner'}:
            raise ValueError('This preview must not call Judge or SetR')
        self.requests.append((role, messages, config))
        return RawOutput('{"cpu_fixture_not_a_prediction":true}')


def run(output):
    started = time.monotonic()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(TARGET), local_files_only=True, trust_remote_code=False)
    native = json.loads((TARGET / 'config.json').read_text())['max_position_embeddings']
    if native != 8192:
        raise ValueError('Expected the verified original Llama3 native 8192 context')
    budget = GenerationConfig(7168, 8192, 1024)
    summaries, manifests = [], {}
    with (output / 'measured_requests.jsonl').open('x', encoding='utf-8') as saved:
        for dataset in DATASETS:
            root = ROOT / 'artifacts/data/exports/partner_rag/s2g_v1_20261123' / dataset
            full, small = DiskCatalog(root / 'full'), DiskCatalog(root / 'smoke')
            manifests[dataset] = fingerprint(root / 'full/manifest.json')
            try:
                keys = list(small)
                queries = list(read_jsonl(root / 'smoke/queries.jsonl'))
                long_smoke = sorted(keys, key=lambda key: len(tokenizer.encode(small[key]['content'],
                    add_special_tokens=False, truncation=False)), reverse=True)[:6]
                # An offline pressure fixture, not retrieval and not the global token maximum.
                long_full = [row[0] for row in full.db.execute(
                    'SELECT chunk_id FROM chunks ORDER BY body_length DESC LIMIT 6')]
                pools = {'smoke_first_six': keys[:6], 'smoke_six_longest_tokens': long_smoke,
                         'full_six_longest_characters_pressure_only': long_full}
                for name, selected in pools.items():
                    backend = CountOnlyBackend()
                    roles = QwenRoles(backend, {'extractor': budget, 'reasoner': budget,
                        'judge': GenerationConfig(32768, 36864, 1024)},
                        citation_id_mode='call_local', document_order_mode='per_turn')
                    candidates = [full.candidate(key) for key in selected]
                    try:
                        sentences = make_sentences(candidates, roles)
                    except Exception as error:
                        summaries.append({'dataset': dataset, 'fixture': name,
                            'status': 'sentence_mapping_error', 'error': str(error)})
                        continue
                    lookup = {c.candidate_id: c for c in candidates}
                    # Explicit upper-input fixture: all supplied sentences become evidence.
                    # This is not the result of an Extractor or a claim of evidence quality.
                    evidence = [Evidence.from_sentence(s, lookup[s.candidate_id]) for s in sentences]
                    counts = defaultdict(lambda: {'requests': 0, 'over_limit': 0, 'maximum_input_tokens': 0})
                    for query in queries:
                        roles.extract(query['Question'], sentences)
                        roles.answer(query['Question'], evidence, document_selection_history=[{
                            'turn': 1, 'selected_candidate_ids': selected}])
                        for role, messages, config in backend.requests[-2:]:
                            measurement = measure_input(tokenizer, messages, config)
                            row = {'dataset': dataset, 'query_id': query['query_id'], 'fixture': name,
                                'role': role, 'candidate_ids': selected, 'sentences': len(sentences),
                                'messages': messages, **measurement,
                                'scope': 'CPU synthetic source pool, no retrieval/selection/extraction predictions'}
                            saved.write(json.dumps(row, ensure_ascii=False) + '\n')
                            stats = counts[role]
                            stats['requests'] += 1
                            stats['over_limit'] += int(not measurement['fits'])
                            stats['maximum_input_tokens'] = max(stats['maximum_input_tokens'], measurement['input_tokens'])
                    summaries.append({'dataset': dataset, 'fixture': name, 'status': 'measured',
                                      'roles': dict(counts)})
            finally:
                full.close()
                small.close()
    receipt = {'status': 'cpu_token_preview_not_live_pipeline', 'summaries': summaries,
        'manifests': manifests, 'tokenizer_path': str(TARGET), 'native_context': native,
        'input_limit_proposal': 7168, 'max_new_tokens_proposal': 1024,
        'budget_confirmed_for_gpu': False, 'automatic_truncation': False,
        'fixture_warning': 'First/source-longest pools are not real Retriever or SetR output; all-sentence Reasoner inputs are pressure fixtures. No QA quality claim.',
        'script': fingerprint(Path(__file__)), 'elapsed_seconds': time.monotonic()-started,
        'model_loaded': False, 'gpu_used': False, 'generation_calls': 0, 'api_calls': 0}
    write_json(output / 'budget_check.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if not args.output.resolve().is_relative_to((ROOT / 'artifacts/runs/02_research/19_llama_downstream_ablation').resolve()):
        raise ValueError('Write into a new independent ablation run')
    run(args.output)
