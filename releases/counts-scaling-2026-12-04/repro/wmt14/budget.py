"""Nominal GEMM only: forward plus two backwards products, except source embedding lookup."""
import mt,random
A,V=mt.A,mt.V
rng=random.Random(777); size=48; batches=[]; d=64; f=128
for ep in range(2):
 ids=list(range(len(A))); rng.shuffle(ids); pool=[]
 for j in range(0,len(ids),size*20):
  b=sorted(ids[j:j+size*20],key=lambda idx:max(map(len,A[idx])))
  pool += [b[k:k+size] for k in range(0,len(b),size)]
 rng.shuffle(pool); batches+=pool
tot=0
for step,ids in enumerate(batches,1):
 s=max(len(A[i][0]) for i in ids)+1
 t=max(len(A[i][1]) for i in ids)+1
 b=len(ids)
 enc=8*s*d*d+4*s*s*d+4*s*d*f
 dec=8*t*d*d+4*t*t*d+4*(s+t)*d*d+4*s*t*d+4*t*d*f
 tot+=3*b*(2*enc+2*dec+2*t*d*V)
 if step in [250,500,1000]: print(step,tot,'nominal training dense GEMM FLOPs',flush=True)
N=0; H=0
for x,y in A:
 n=len(y)
 H+=4*(n+1)-3 if n>=1 else 2
 for j in range(n):
  if x:
   pos=(j+.5)*len(x)/n-.5;p=min(len(x)-1,max(0,round(pos)))
   N+=min(len(x),p+2)-max(0,p-1)
print('position Counts fit native nominal vote increments',N,H,N+H,'not FLOPs',flush=True)
