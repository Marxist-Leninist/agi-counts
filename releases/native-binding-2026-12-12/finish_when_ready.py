#!/usr/bin/env python3
"""Run the single frozen evaluation after all study workers finish."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import time

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, required=True)
a = p.parse_args()
r = a.root.resolve()
launch = json.loads((r/'launch-v1.json').read_text())
deadline = datetime.fromisoformat(launch['started_utc'].replace('Z', '+00:00')).timestamp()+1810
receipt = r/'evaluation-supervision.json'
if receipt.exists() or (r/'aggregate-v1').exists():
    raise SystemExit('Evaluation already attempted; reconcile its receipt')
while time.time() < deadline:
    complete = all((r/f'runs-seed{s}'/'completion.json').exists() for s in [22,33])
    complete = complete and all((r/'runs-v1'/'seed11'/kind/'training.json').exists()
                                for kind in ['pointer_alone','hybrid'])
    if complete:
        break
    time.sleep(2)
args = ['python3','-u','evaluate_existing.py','--dataset','data',
        '--cache','native-cache.jsonl','--cache-receipt','native-cache-receipt.json',
        '--seed-run','11=runs-v1','--seed-run','22=runs-seed22',
        '--seed-run','33=runs-seed33','--output','aggregate-v1']
data = {'status':'evaluation_intent','args':args,
        'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        'note':'Evaluator enforces all six fit and identity gates before scoring held-out cases.'}
receipt.write_text(json.dumps(data,indent=2)+'\n')
result = subprocess.run(args,cwd=r)
data['returncode'] = result.returncode
data['status'] = 'evaluation_command_completed' if result.returncode == 0 else 'evaluation_command_failed'
receipt.write_text(json.dumps(data,indent=2)+'\n')
raise SystemExit(result.returncode)
