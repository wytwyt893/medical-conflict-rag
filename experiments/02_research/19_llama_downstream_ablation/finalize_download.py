"""Wait only for this authorized download, then run CPU identity checks and exit."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
def main(download_run):
    download_run.resolve().relative_to((ROOT/'artifacts/runs/02_research/19_llama_downstream_ablation').resolve())
    status_path=download_run/'status.json';output=download_run/'model_validation.json'
    started=time.monotonic()
    while time.monotonic()-started<4*3600:
        status=json.loads(status_path.read_text())
        print('DOWNLOAD_STATE '+status['state'],flush=True)
        if status['state']=='failed':
            print('STOP: transfer failed; do not restart',flush=True)
            return 1
        if status['state']=='completed':
            result=subprocess.run([sys.executable,'-B',str(HERE/'validate_model.py'),'--full','--output',str(output)],cwd=ROOT)
            if result.returncode:
                return result.returncode
            print('CPU_FINALIZATION_COMPLETE; no GPU, API or benchmark follows',flush=True)
            return 0
        time.sleep(30)
    print('STOP: four-hour download observation budget reached; no restart',flush=True)
    return 1


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download-run',type=Path,required=True)
    args=parser.parse_args();raise SystemExit(main(args.download_run))
