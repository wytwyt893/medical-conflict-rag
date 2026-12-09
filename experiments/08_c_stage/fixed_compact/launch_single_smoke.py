import os
import sys
import fcntl
import subprocess
from pathlib import Path

import tempomed_single_smoke as s
from run import gpu_snapshots, idle

index = int(sys.argv[1])
assert index in (0, 1)

manifest = s.q.load(s.OUT / "manifest.json")
assert manifest["questions"] == [s.TARGET]
assert manifest["extractor_variant"] == s.EXT
assert manifest["code"] == s.versions()
assert not (s.OUT / "model_calls.jsonl").exists()
assert not (s.OUT / "samples").exists()

def get_gpu():
    return next(x for x in gpu_snapshots()
                if x["index"] == index)

snap = get_gpu()
assert idle(snap, s.q.BASE["gpu"]), "GPU not idle"

lock = (
    s.q.ROOT
    / s.q.BASE["gpu"]["lock_directory"]
    / f"gpu{index}.lock"
)

with lock.open("a+") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)

    assert idle(get_gpu(), s.q.BASE["gpu"])

    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=snap["uuid"],
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="2",
    )

    print("Extractor:", s.EXT, flush=True)
    print("Physical GPU:", index, flush=True)
    print("GPU UUID:", snap["uuid"], flush=True)

    subprocess.run(
        [
            sys.executable,
            "-Bu",
            str(Path(s.__file__).resolve()),
            "worker",
            snap["uuid"],
        ],
        env=env,
        check=True,
        pass_fds=(lk.fileno(),),
    )

    print("SMOKE WORKER COMPLETED", flush=True)
