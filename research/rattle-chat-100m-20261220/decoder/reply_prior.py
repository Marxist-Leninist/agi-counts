"""Read-only projection: marginalize the exact first-assistant-token rows."""
import hashlib,struct,json
from pathlib import Path
import numpy as np
p=Path('../production');m=json.loads((p/'checkpoint.json').read_text())
x=np.memmap(p/'100m.ckpt',dtype=np.dtype([('k','<u8'),('v','<u4')]),offset=28,mode='r',shape=(m['entries'],))
c=np.zeros(262143,dtype=np.uint64);rows=0
for i in range(0,len(x),1<<20):
 d=x[i:i+(1<<20)];k=d['k'];take=(k>>54==3)&(((k>>18)&262143)==262143)
 ts=(k[take]&262143).astype(np.int64); counts=d['v'][take]
 assert np.all(ts<262143)
 np.add.at(c,ts,counts.astype(np.uint64));rows+=len(ts)
path=Path('reply-start-prior.bin')
active=np.flatnonzero(c)
with path.open('xb') as f:
 f.write(b'SGOPEN01'+bytes.fromhex(m['sha256'])+struct.pack('<I',len(active)))
 for t in active:f.write(struct.pack('<II',int(t),int(c[t])))
out={'checkpoint_sha256':m['sha256'],'rows_marginalized':rows,'opening_tokens':len(active),'sample_mass':int(c.sum()),'prior_sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest(),'bytes':path.stat().st_size}
Path('reply-start-prior.json').write_text(json.dumps(out,indent=2))
print(out,flush=True)
