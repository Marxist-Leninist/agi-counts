#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
exec 8>full-run.lock; flock -n 8
export TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS=2
mkdir -p production
echo "RUN_STARTED $(date -u +%FT%TZ) phase=verified_synthetic_tokenization"
if ! test -f production/train.json; then
 .venv/bin/python -u feeder.py 150000000 production/train.pack
fi
read -r total content < <(.venv/bin/python -c 'import json; d=json.load(open("production/train.json")); print(d["template_inclusive_tokens"],d["generated_content_tokens"])')
test "$content" -ge 150000000
test "$total" -le 180000000
echo "phase=native_rattle_count_updates on_tokens=$total"
if ! test -f production/buckets/manifest.json; then
 bash partition/run.sh "$PWD/production/train.pack" "$PWD/production/buckets" "$total"
fi
echo "phase=native_rattle_global_top_100000000"
df -PB1 . | awk 'END {exit !($4>=4500000000)}'
merge/merge "$PWD/production/buckets" 100000000 "$PWD/production/100m.ckpt.partial"
.venv/bin/python - <<'PY'
import json,hashlib,os,struct
from pathlib import Path
p=Path('production/100m.ckpt.partial')
with p.open('rb') as f:
 assert f.read(8)==b'SGCT100M'
 n,n_updates,m=struct.unpack('<QQI',f.read(20))
 assert n==100000000 and n_updates>=n and m>=1
 assert p.stat().st_size==28+12*n
 for i in (0,1,n//2,n-2,n-1):
  f.seek(28+i*12); key,freq=struct.unpack('<QI',f.read(12))
  assert key<1<<56 and freq>=m
 f.seek(0);sha=hashlib.file_digest(f,'sha256').hexdigest()
 final=p.with_suffix('')
 os.replace(p,final)
 data=dict(status='ready',entries=n,all_updates=n_updates,min_count=m,bytes=final.stat().st_size,sha256=sha)
 q=Path('production/checkpoint.json.partial');q.write_text(json.dumps(data))
 os.replace(q,q.with_suffix(''))
 print('EXACT_100M_CHECKPOINT_COMMITTED',json.dumps(data))
PY
