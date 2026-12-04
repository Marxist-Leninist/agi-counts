import collections as c, random, json,re,sys
from pathlib import Path
import pyarrow.parquet as pq
root=Path('.')
def read(f):return [(p['translation']['en'],p['translation']['de']) for p in pq.read_table(f+'.parquet',columns=['translation']).to_pylist()]
pat=re.compile(r"\w+(?:['’]\w+)*|[^\w\s]",re.UNICODE)
def plem(s):return pat.findall(s)
A=[(plem(s)[:64],plem(t)[:64]) for s,t in json.loads((root/'data.json').read_text())]
E=c.Counter(w.casefold() for s,t in A for w in s); G=c.Counter(w for s,t in A for w in t)
en={w:i+1 for i,w in enumerate(w for w,n in E.items() if n>=3)}
de={w:i+1 for i,w in enumerate(w for w,n in G.items() if n>=3)}
(root/'lex-vocab.json').write_text(json.dumps(list(de),ensure_ascii=False))
def write(out,v):out.write(str(len(v))+' '+' '.join(map(str,v))+'\n')
with open('lex-train.dat','w') as out:
 out.write(f'{len(A)} {len(en)+1} {len(de)+1}\n')
 for s,t in A: write(out,[en.get(w.casefold(),0) for w in s]);write(out,[de.get(w,0) for w in t])
V=read('validation'); ids=random.Random(29017).sample(range(len(V)),180)
sets=[('dev',[V[i] for i in ids]),('test',read('test'))]
for name,v in sets:
 with open(f'lex-{name}.dat','w') as out:
  out.write(f'{len(v)}\n')
  for s,t in v:write(out,[en.get(w.casefold(),0) for w in plem(s)[:160]])
 (root/f'lex-{name}-data.json').write_text(json.dumps([[plem(s)[:160],t] for s,t in v],ensure_ascii=False))
