import mt
from collections import Counter,defaultdict
import time
T=time.perf_counter()
lens=(0,1,2,3,4,8)
G={o:defaultdict(Counter) for o in lens}
for src,tgt in mt.A:
 h=src+[mt.BOS]
 for t in tgt+[mt.EOS]:
  for o,g in G.items():
   if len(h)>=o:g[tuple(h[-o:]) if o else ()][t]+=1
  h.append(t)
print('RAW SUFFIX TRAIN',time.perf_counter()-T,'unique counts',sum(sum(len(x) for x in a.values()) for a in G.values()),flush=True)
D={o:{h:(sum(c.values()),len(c),c.most_common(8)) for h,c in g.items()} for o,g in G.items()}
del G
def gen(src):
 h=src+[mt.BOS]; out=[]
 for j in range(min(100,round(len(src)*1.55+10))):
  p={}; denom=1.
  for o,g in D.items():
   q=g.get(tuple(h[-o:]) if o else ())
   if q is None: continue
   n,s,c=q
   alpha=(256 if o<=1 else .125)+4*s
   f=alpha/(alpha+n)
   denom*=f
   for t,w in c:p[t]=p.get(t,0.)+w/(alpha+n)/denom
  if not p:break
  t=max(p,key=p.get)
  if t==mt.EOS:break
  h.append(t);out.append(t)
 return mt.dec(out)
S=time.perf_counter()
mt.score('counts-suffix-only',[gen(src) for src in mt.X])
print('RAW SUFFIX EVAL',time.perf_counter()-S,flush=True)
