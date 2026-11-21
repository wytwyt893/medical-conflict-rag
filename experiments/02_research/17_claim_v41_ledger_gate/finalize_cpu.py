"""模型已完成、原汇总文件冲突时的CPU恢复；不改原状态或重新调用模型。"""
from importlib import import_module
from pathlib import Path
import ast
import hashlib
import tarfile
import sys

ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
T=import_module('experiments.02_research.17_claim_v41_ledger_gate.run')

def verify_execution(run):
    m=T.get(run/'run_manifest.json');T.R.verify(m['files']);T.R.verify(T.get(run/'protected_inputs.json'))
    active_run=Path(T.__file__)
    with tarfile.open(run/'source_snapshot.tar.gz','r:gz') as archive:
        for record in m['code_files']:
            path=ROOT/record['path'];source=archive.extractfile(record['path']).read()
            if hashlib.sha256(source).hexdigest()!=record['sha256']:raise T.I.IdentityError('Archived runtime code differs from manifest')
            if path!=active_run:
                if T.S.file_hash(path)!=record['sha256']:raise T.I.IdentityError('Current parsing/validation code differs from runtime')
            else:
                before=ast.parse(source.decode());after=ast.parse(path.read_text())
                # 只允许在运行结束后修CPU草稿输出目录；模型调用、Prompt、解析/汇总逻辑原样。
                keep=lambda tree:ast.dump(ast.Module(body=[n for n in tree.body if not isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) or n.name!='prepare'],type_ignores=[]),include_attributes=False)
                if keep(before)!=keep(after):raise T.I.IdentityError('Post-run patch changed more than CPU preparation')
    return dict(runtime_archive_verified=True,only_cpu_preparation_patch_allowed=True,history_files=len(T.get(run/'protected_inputs.json')))

def publish_separately(run,rows):
    target=run/'cpu_finalization_01';target.mkdir(exist_ok=False)
    # 仅复制3份小型输入供原汇总函数读取；旧文件保持字节不变。
    refs=[]
    for name in ('legacy_v4_replay.json','frozen_result_ledger.jsonl','model_calls.jsonl'):
        source=run/name
        with (target/name).open('xb') as f:f.write(source.read_bytes())
        refs.append(dict(path=str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source),bytes=source.stat().st_size,sha256=T.S.file_hash(source)))
    T.K.write_json(target/'input_refs.json',dict(original_files=refs,original_run=str(run.relative_to(ROOT)) if run.is_relative_to(ROOT) else str(run),gpu_restarted=False))
    T.publish(target,rows)
    return target

def finalize(run):
    verification=verify_execution(run);state=T.get(run/'status.json')
    if state['status']!='critical_stopped' or state.get('error_type')!='FileExistsError':raise PermissionError('This recovery only handles the recorded post-generation publication collision')
    if T.get(run/'gpu_approval.json')['gpu_approved']:raise PermissionError('GPU approval must already be closed')
    calls=T.read(run/'model_calls.jsonl');rows=T.read(run/'stage_b_results.jsonl');jobs=T.read(run/'stage_b_inputs.jsonl')
    if len(calls)!=len(rows) or len(calls)!=len(jobs) or len(calls)!=2:raise T.I.IdentityError('Exactly two complete saved calls are required; no GPU retry')
    records=T.read(run/'sentence_registry.jsonl');data=T.get(run/'fixed_input.json');base=T.read(run/'frozen_result_ledger.jsonl')
    for call,row,job in zip(calls,rows,jobs):
        if call['messages']!=job['messages'] or call['raw']['finish_reason']!='stop':raise T.I.IdentityError('Saved generation identity/finish differs')
        replay=T.L.receive(T.I.RawOutput(call['raw']['text'],call['raw']['finish_reason']),base,records,job['document_id'],{c['candidate_id']:c for c in data['selected_chunks']})
        if replay!=row['validation']:raise T.I.IdentityError('CPU replay differs from original per-document validation')
    target=publish_separately(run,rows)
    T.K.write_json(target/'status.json',dict(status='cpu_finalized_after_publication_error',date=T.R.now(),original_gpu_status=state,
        new_gpu_calls=0,raw_replay_equal=True,verification=verification))
    print('CPU-only finalization complete:',target)
    return target

if __name__=='__main__':finalize(ROOT/T.cfg()['run'])
