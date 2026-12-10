"""Resume only the frozen held-out plan; development outputs are used for offline scoring."""
import fcntl
import os
import subprocess
import sys
import time

from util import ROOT, checkpoint, read, save, sha


def run():
    logs = ROOT / "logs"
    lock = (logs / "queue.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    auth = read(ROOT / "configs/authorization.json")
    assert auth["approved"] and auth["phase"] == "new"
    for file, key in (("run_manifest.json", "manifest_sha256"),
                      ("configs/frozen_pipeline.json", "frozen_pipeline_sha256"),
                      ("configs/input_lock.json", "input_lock_sha256")):
        assert sha(ROOT / file) == auth[key], file
    manifest = read(ROOT / "run_manifest.json")
    assert sha(ROOT / "configs/new_data_frozen.json") == manifest["data_lock_sha256"]
    for lockfile in ("configs/frozen_pipeline.json", "configs/new_data_frozen.json"):
        for file, digest in read(ROOT / lockfile).items():
            assert sha(ROOT / file) == digest, file
    assert time.time() < manifest["generation_deadline"]
    workers = {}
    monitor = None

    def status(stage, **extra):
        save(ROOT / "outputs/queue_status.json", dict(stage=stage, time=time.time(),
             pid=os.getpid(), workers={m: p.pid for m, p in workers.items()}, **extra))
        print(time.strftime("%F %T"), stage, extra, flush=True)

    def start(script, args, filename):
        with (logs / filename).open("a") as log:
            return subprocess.Popen([sys.executable, "-uB", str(ROOT / "scripts" / script), *args],
                                    stdout=log, stderr=subprocess.STDOUT)

    try:
        status("starting")
        monitor = start("resource_monitor.py", [], "monitor.log")
        for m in auth["models"]:
            workers[m] = start("worker.py", [m, "new"], m + "_new.log")
        status("new")
        checkpoint("2.4", "running", ["data/new_plan.json"], ["outputs/8B", "outputs/27B"],
                   ["240 frozen IDs, 480 generations per model"], ["new data only"], [], "2.5")
        codes = {m: p.wait() for m, p in workers.items()}
        save(logs / "new_exit.json", codes)
        complete = all(code == 0 and read(ROOT / "outputs" / m / "status.json")["status"] == "complete"
                       and len(list((ROOT / "outputs" / m).glob("P*/N*.json"))) == 480
                       for m, code in codes.items())
        status("scoring", complete=complete)
        subprocess.run([sys.executable, "-B", str(ROOT / "scripts/report.py"), "--close"], check=True)
        status("closed" if complete else "stopped", complete=complete, exit_codes=codes)
        save(logs / "queue_exit.json", {"exit_code": 0 if complete else 2, "complete": complete})
        return 0 if complete else 2
    except BaseException as error:
        for p in workers.values():
            if p.poll() is None:
                p.terminate()
            p.wait()
        status("stopped", error=repr(error))
        save(logs / "queue_exit.json", {"exit_code": 1, "error": repr(error)})
        raise
    finally:
        if monitor is not None:
            monitor.wait(timeout=45)


if __name__ == "__main__":
    sys.exit(run())
