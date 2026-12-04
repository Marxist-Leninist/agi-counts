import os,pyarrow.parquet as pq, json,random
from pathlib import Path
import sacrebleu,collections as c
from sacrebleu.metrics import BLEU,CHRF
a=[x['translation'] for x in pq.read_table('test.parquet').to_pylist()]
pred={p.name.split('.')[0]:json.loads(p.read_text()) for p in Path('.').glob('*.pred.json')}
for split in ['HF-3003','wmt14','wmt14/full']:
 if split=='HF-3003': ids=list(range(len(a))); ref=[x['de'] for x in a]
 else:
  off_en=open(sacrebleu.get_source_file(split,'en-de')).read().splitlines()
  ref=open(sacrebleu.get_reference_files(split,'en-de')[0]).read().splitlines()
  h=c.defaultdict(list)
  for i,x in enumerate(a): h[x['de']].append(i)
  ids=[next((i for i in h[r] if a[i]['en']==s),h[r][0]) for s,r in zip(off_en,ref)]
 print(split,'size',len(ids),'unique',len(set(ids)))
 badref=ref[31:]+ref[:31]
 for key,y in pred.items():
  v=[y[i] for i in ids]
  for tag,r in [('paired',ref),('shifted',badref)]:
    print(key,tag,round(BLEU().corpus_score(v,[r]).score,4),round(CHRF().corpus_score(v,[r]).score,4))
