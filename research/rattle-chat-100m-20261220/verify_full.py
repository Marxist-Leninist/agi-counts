"""Independent full-row verifier against the independently compacted native Rattle ledger."""
import hashlib,json,struct
from pathlib import Path
import numpy as np
p=Path('production');c=p/'100m.ckpt'
m=json.loads((p/'checkpoint.json').read_text())
train=json.loads((p/'train.json').read_text())
hist=json.loads((p/'buckets/manifest.json').read_text())
roots=list(p.glob('compact-*'));assert len(roots)==1
root=roots[0]
kind=np.dtype([('key','<u8'),('count','<u4')])
assert c.stat().st_size==1_200_000_028 and train['generated_content_tokens']==150_003_227
with c.open('rb') as f:
 assert f.read(8)==b'SGCT100M'
 n,N,cut=struct.unpack('<QQI',f.read(20))
 assert n==100_000_000 and N==621_713_358 and cut>=1
got=np.memmap(c,mode='r',dtype=kind,offset=28,shape=(n,))
def shard(i):return root/f'part-{i}.u64le'
over=sum(np.count_nonzero(np.fromfile(shard(i),dtype=kind)['count']>cut) for i in range(256))
ties=n-over;remaining=ties
assert ties>=0
distinct=0;cursor=0
for i in range(256):
 a=np.fromfile(shard(i),dtype=kind)
 k=a['key']; v=a['count']
 assert np.all(k[1:]>k[:-1]) and np.all(k<1<<56) and np.all(v>0)
 z=k^(k>>32);y=z^(z>>16)
 assert np.all(((y^(y>>8))&255)==i)
 assert int(v.sum(dtype=np.uint64))==hist['bucket_counts'][i]
 take=(v>cut)
 pool=np.flatnonzero(v==cut)
 nt=min(remaining,len(pool));take[pool[:nt]]=True;remaining-=nt
 expected=a[take]
 assert np.array_equal(got[cursor:cursor+len(expected)],expected),i
 cursor+=len(expected);distinct+=len(a)
assert remaining==0 and cursor==n and distinct==128_439_526
with c.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
assert sha==m['sha256']
result={'entries_compared':n,'distinct_candidates':distinct,'updates':N,'threshold':cut,'above_threshold':int(over),'tie_rows':int(ties),'sha256':sha,'bytes':c.stat().st_size}
(p/'independent-exact-rank.json').write_text(json.dumps(result))
print('FULL_EXACT_RANK_VERIFIED',json.dumps(result))
