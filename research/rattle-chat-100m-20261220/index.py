"""Derive a tiny bucket directory from the verified checkpoint; no model modification."""
import json,struct
from pathlib import Path
import numpy as np
p=Path('production')
m=json.loads((p/'independent-exact-rank.json').read_text())
assert m['entries_compared']==100_000_000
d=np.memmap(p/'100m.ckpt',mode='r',dtype=np.dtype([('k','<u8'),('v','<u4')]),offset=28,shape=(m['entries_compared'],))
counts=np.zeros(256,dtype=np.int64)
for i in range(0,len(d),1<<20):
 k=d['k'][i:i+(1<<20)];z=k^(k>>32);z=z^(z>>16);b=((z^(z>>8))&255).astype(np.int32)
 counts+=np.bincount(b,minlength=256)
stops=[0]+list(map(int,counts.cumsum()))
for b in range(256):
 for i in (stops[b],stops[b+1]-1):
  assert 0<=i<len(d) and int(d['k'][i]).to_bytes(8,'little')[7]==0
  key=int(d['k'][i]); z=key^(key>>32);z=z^(z>>16)
  assert (z^(z>>8))&255==b
(p/'buckets.idx').write_bytes(b'SGIDX100'+bytes.fromhex(m['sha256'])+struct.pack('<257Q',*stops))
assert len(stops)==257
print('verified',len(stops)-1,'buckets; offsets end at',stops[-1])
