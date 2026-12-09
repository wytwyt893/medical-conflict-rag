import os
import sys
import fcntl
import subprocess
from pathlib import Path

import tempomed_joint_e1 as s
from run import gpu_snapshots, idle

index = int(sys.argv[1])
assert index in (0, 1)
assert s.SHARD in ('smoke', f'gpu{index}')

manifest = s.q.load(s.OUT / 'manifest.json')

assert len(manifest['questions']) == s.TOTAL
assert len(set(manifest['questions'])) == s.TOTAL
assert manifest['extractor_variant'] == '4B'
assert manifest['structured_claim'] is False
assert manifest['structured_relation'] is False
assert manifest['code'] == s.versions()
assert manifest['e1_code_sha256'] == s.q.sha(s.E1_PATH)
assert manifest['e1_prompt_sha256'] == s.q.sha(s.E1_PROMPT)

assert not (s.OUT / 'model_calls.jsonl').exists()
assert not (s.OUT / 'samples').exists()

def get_gpu():
    return next(
        x for x in gpu_snapshots()
        if x['index'] == index
    )

snap = get_gpu()
assert idle(snap, s.q.BASE['gpu']), 'GPU not idle'

lock = (
    s.q.ROOT /
    s.q.BASE['gpu']['lock_directory'] /
    f'gpu{index}.lock'
)

with lock.open('a+') as lk:
    fcntl.flock(
        lk, fcntl.LOCK_EX | fcntl.LOCK_NB
    )

    assert idle(get_gpu(), s.q.BASE['gpu'])

    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=snap['uuid'],
        HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1',
        OMP_NUM_THREADS='2'
    )

    print('SHARD:', s.SHARD, flush=True)
    print('QUESTIONS:', s.TOTAL, flush=True)
    print('GPU:', index, flush=True)
    print('GPU UUID:', snap['uuid'], flush=True)
    print('EXTRACTOR: Historical E1 4B', flush=True)
    print('JUDGE: Original 4B', flush=True)
    print('REASONER: 8B', flush=True)
    print('CLAIM: DISABLED', flush=True)
    print('RELATION: DISABLED', flush=True)

    subprocess.run(
        [
            sys.executable,
            '-Bu',
            str(Path(s.__file__).resolve()),
            'worker',
            snap['uuid']
        ],
        env=env,
        check=True,
        pass_fds=(lk.fileno(),)
    )

    print('JOINT E1 WORKER COMPLETED', flush=True)
