import array,random,math,subprocess,io,csv
from collections import Counter,defaultdict
R=random.Random(611)
docs=[]
for j in range(911):
 docs.extend([R.randrange(5)*2 for _ in range(R.randrange(4,29))]+[2969,238,252])
array.array('I',docs).tofile(open('parity.bin','wb'))
out=subprocess.run(['./scaling.exec','parity.bin'],capture_output=True,text=True,check=True)
rows=list(csv.DictReader(io.StringIO(out.stdout)))
N=len(docs);m=N//12;mid=N//2-m//2
ends=[j+3 for j in range(N-2) if docs[j:j+3]==[2969,238,252]]
rs=[(s,e) for s,e in zip([0]+ends,ends) if s>=m and e<=N-m and (e<=mid or s>=mid+m)]
mask=(1<<64)-1
def mixer(x):
 x=(x+0x9e3779b97f4a7c15)&mask
 x=((x^(x>>30))*0xbf58476d1ce4e5b9)&mask
 x=((x^(x>>27))*0x94d049bb133111eb)&mask
 return x^(x>>31)
rs.sort(key=lambda o:mixer(o[0]+611))
x=[v for l,j in rs for v in docs[l:j]]
ws=(.01,.025,.05,.1,.2,.35,.5,.65,.8,.95)
dn=min(4096,m-8)
qdev=[mid+8+(2*j+1)*(m-8)//(2*dn) for j in range(dn)]
qtest=list(range(8,m))+list(range(N-m+8,N))
max_delta=0
for d in sorted(set(int(r['D']) for r in rows)):
 u=Counter(x[:d]); unigram=max(u,key=lambda v:(u[v],-v)); f=lambda v:(u[v]+.1)/(d+.1*201000)
 counts=Counter((tuple(x[i-k:i][::-1]),x[i]) for k in range(1,9) for i in range(k,d))
 inds=sorted(counts,key=lambda kv:(-counts[kv],len(kv[0]),kv[0],kv[1]))
 for r in (r for r in rows if int(r['D'])==d):
  groups=defaultdict(Counter)
  for ctx,v in inds[:int(r['P'])]:
   groups[ctx][v]=counts[ctx,v]
  def query(i):
   v=docs[i]
   for k in range(8,0,-1):
    co=groups.get(tuple(docs[i-k:i][::-1]))
    if co:
     return co[v]/sum(co.values()), f(v), max(co,key=lambda w:(co[w],-w))==v
   return f(v),f(v),unigram==v
  D=[query(i) for i in qdev]; H=[query(i) for i in qtest]
  LL=lambda xy,w:-sum(math.log2((1-w)*a+w*b) for a,b,_ in xy)/len(xy)
  w=min(ws,key=lambda w:LL(D,w)); vals=[(LL(H,w),float(r['test_bits'])),(LL(H,.01),float(r['fixed01_test_bits'])),(sum(c for a,b,c in H)/len(H),float(r['test_top1']))]
  dif=max(abs(a-b) for a,b in vals);max_delta=max(max_delta,dif)
  assert dif<1e-6,(r,vals,dif)
print(f'PASS {len(rows)} profiles, full independent brute-force sort, max metric error {max_delta:.2g}.')
