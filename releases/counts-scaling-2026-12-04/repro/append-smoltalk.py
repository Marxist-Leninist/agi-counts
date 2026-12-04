import json,re,sys,hashlib,os
from pathlib import Path
import pyarrow.parquet as pq
t=Path(sys.argv[1]); old=Path(sys.argv[2]); exclusions=Path(sys.argv[3])
sha=lambda b:hashlib.sha256(b).hexdigest()
b=(old/'chat-dictionary.txt').read_bytes(); raw=b.decode(); offs=json.loads((old/'chat-dictionary.roles.json').read_text())['q_utf16']
base_sha='abdcb083979d63e5533aa292e4e62352b9d0fd3cdc5acec1507fda45fef038c5'
assert len(offs)==220496 and sha(b)==base_sha and b.endswith(' ␞'.encode())
norm=lambda x:' '.join(re.findall(r'[^\W_]+',x.casefold()))
jslen=lambda x:len(x.encode('utf-16-le'))//2
seen={norm(s.encode('utf-16-le')[:n*2].decode('utf-16-le')) for n,s in zip(offs,raw.split(' ␞ '),strict=True)}
assert len(seen)==len(offs)
del raw
exclude=set(json.loads(exclusions.read_text()))
assert len(exclude)==108
deny=re.compile(r'@|https?://|[\x00-\x1f]|␞|(?:\d[ -]?){9,}|-----begin|(?:^|\s)(?:system|developer|user|assistant)\s*:|\b(?:password|api key|oauth token|home address|credit card number|malware|exploit|ransomware|bioweapon|porn|suicide|privilege escalation|bomb making)\b',re.I)
cap=115_100_000
assert 100_000_000<=cap<=130_000_000
new=0; h=hashlib.sha256(b); details={}; nb=0
temp=t/'double.txt.part'; final=t/'double.txt'
with temp.open('xb') as out:
    out.write(b)
    del b
    for shard in ('00001','00002'):
        accepted=0; visited=0
        par=pq.ParquetFile(t/(shard+'.parquet'))
        for batch in par.iter_batches(columns=['messages'],batch_size=384,use_threads=False):
            for row in batch.to_pylist():
                visited+=1
                ms=row.get('messages') or []
                if any(not isinstance(m.get('content'),str) for m in ms): continue
                if any(norm(m['content']) in exclude for m in ms): continue
                for q,a in zip(ms,ms[1:]):
                    if q.get('role')!='user' or a.get('role')!='assistant':continue
                    x=' '.join(q['content'].split()).rstrip('?!.,:;')+'?'
                    y=' '.join(a['content'].split())
                    k=norm(x)
                    if not 5<=len(x)<=2300 or not 5<=len(y)<=2400 or k in seen or k in exclude or deny.search(x+' '+y):continue
                    if sum(c.isascii() for c in x+y)/len(x+y)<.93: continue
                    record=(' '+x+' '+y+' ␞').encode()
                    if len(record)>4406: continue
                    if nb+len(record)>cap:continue
                    assert b'\n' not in record and b'\r' not in record
                    out.write(record); h.update(record); nb+=len(record); offs.append(jslen(x)); seen.add(k)
                    new+=1; accepted+=1
                if nb>=cap-4096: break
            if nb>=cap-4096: break
        details[shard]=dict(accepted_pairs=accepted,visited_rows=visited,shard_total_rows=par.metadata.num_rows)
        print(shard,accepted,visited,nb,flush=True)
        if nb>=cap-4096:break
assert nb>=cap-4096 and len(seen)==len(offs)
assert temp.stat().st_size==115103008+nb
hx=h.hexdigest()
(t/'double.roles.json').write_text(json.dumps(dict(base_sha256=hx,q_utf16=offs)))
os.replace(temp, final)
manifest=dict(parent_sha=base_sha,sha=hx,base_pairs=220496,pairs=len(offs),extra_pairs=new,bytes=final.stat().st_size,added_bytes=nb,pin='5feaf2fd3ffca7c237fc38d1861bc30365d48ffa',excluded_prompt_forms=len(exclude),shards=details)
(t/'double.manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(manifest,indent=2),flush=True)

