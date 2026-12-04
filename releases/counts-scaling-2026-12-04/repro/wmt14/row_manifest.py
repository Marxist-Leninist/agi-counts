"""Recreate physical parquet row indices, without exporting sentence text."""
import bisect
import csv
import json
import random
import sys
import unicodedata
from pathlib import Path
import pyarrow.parquet as pq

def norm(s):
    return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())

def rows(path):
    return (x['translation'] for x in pq.read_table(path).to_pylist())

source = Path(sys.argv[1])
dest = Path(sys.argv[2])
blocked={norm(r['en']) for split in ('test','validation') for r in rows(source/(split+'.parquet'))}
train=pq.ParquetFile(source/'train.parquet')
candidate=sorted(random.Random(777).sample(range(train.metadata.num_rows),28800))
kept=[]; seen=set(); start=0
for group in range(train.num_row_groups):
    end=start+train.metadata.row_group(group).num_rows
    take=candidate[bisect.bisect_left(candidate,start):bisect.bisect_left(candidate,end)]
    tab=train.read_row_group(group,columns=['translation']).take([j-start for j in take]).column(0).to_pylist() if take else []
    for j,r in zip(take,tab,strict=True):
        x,y=r['en'],r['de']; h=norm(x)
        if h not in blocked and h not in seen and 5<=len(x.split())<=42 and 5<=len(y.split())<=46:
            kept.append((j,x,y)); seen.add(h)
    start=end
random.Random(777).shuffle(kept)
kept=kept[:24000]
assert len(kept)==24000
if (source/'data.json').exists():
    assert [[a,b] for _,a,b in kept]==json.loads((source/'data.json').read_text())
with dest.open('w',encoding='utf-8',newline='') as f:
    wr=csv.writer(f);wr.writerow(('split','replay_order','shard','physical_row_zero_based'))
    wr.writerows(('train',i,0,row) for i,(row,_,_) in enumerate(kept))
    for split in ('validation','test'):
        n=pq.ParquetFile(source/(split+'.parquet')).metadata.num_rows
        wr.writerows((split,i,0,i) for i in range(n))
