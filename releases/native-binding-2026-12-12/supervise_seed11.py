#!/usr/bin/env python3
"""Stop only this study's original sequential worker after seed 11 is complete.

Seeds 22 and 33 run independently with the identical fixed training settings.
This supervisor prevents duplicate seed work; it never touches another job.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import time

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, required=True)
a = p.parse_args()
root = a.root.resolve()
launch = json.loads((root/'launch-v1.json').read_text())
pid = launch['pid']
deadline = datetime.fromisoformat(launch['started_utc'].replace('Z', '+00:00')).timestamp() + 1810
receipt = root/'seed11-supervision.json'
if receipt.exists():
    raise SystemExit('Prior supervisor receipt exists; reconcile instead of repeating')

while time.time() < deadline:
    records = []
    for kind in ['pointer_alone', 'hybrid']:
        f = root/'runs-v1'/'seed11'/kind/'training.json'
        try:
            row = json.loads(f.read_text())
            assert row['seed'] == 11 and row['mode'] == kind
            records.append(row)
        except (FileNotFoundError, json.JSONDecodeError):
            pass
    if len(records) == 2:
        proc = Path('/proc')/str(pid)
        if proc.exists():
            command = (proc/'cmdline').read_bytes().split(b'\0')
            if command[:2] != [b'timeout', b'1900s'] or b'learned_pointer.py' not in command:
                raise RuntimeError('Original PID identity differs; refusing to stop it')
            if (proc/'cwd').resolve() != root or os.getpgid(pid) != pid:
                raise RuntimeError('Original process scope differs; refusing to stop it')
            data = {'status': 'stop_intent_after_seed11_complete', 'pid': pid,
                    'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                    'completed_seed11_modes': [r['mode'] for r in records],
                    'reason': 'Avoid duplicate seeds 22/33; independent train-only workers run identical settings.'}
            receipt.write_text(json.dumps(data, indent=2)+'\n')
            os.killpg(pid, signal.SIGTERM)
            data['status'] = 'stop_sent_after_seed11_complete'
            receipt.write_text(json.dumps(data, indent=2)+'\n')
            print(json.dumps(data), flush=True)
        else:
            receipt.write_text(json.dumps({'status': 'original_worker_already_ended', 'seed11_complete': True})+'\n')
        break
    time.sleep(0.5)
else:
    receipt.write_text(json.dumps({'status': 'common_deadline_reached', 'seed11_complete': False, 'stop_sent': False})+'\n')
