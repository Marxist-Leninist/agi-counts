"""Reproduce a controlled, synthetic next-byte graph-chaining benchmark."""
import argparse,collections,hashlib,importlib.util,json,pathlib,random,re,statistics,time
a=argparse.ArgumentParser(__doc__);a.add_argument('--source',required=True);a.add_argument('--checkpoint',required=True);a.add_argument('--output',required=True);args=a.parse_args()
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
spec=importlib.util.spec_from_file_location('counts',args.source);c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
assert sha(args.checkpoint)=='7ee55881119b970609b5cfc921a602ef5f56e3f74f9d9c5832bc87649b54dcca'
assert sha(args.source)=='e76d635c281c4f4c52d69f5730120d24e65abe363dcc0e61fb10d165f62397b5'
c.CNT1_PATH=args.checkpoint; tables=c.load_tables(); A,B=65,66; L=(A,B)
seed=7410791;rng=random.Random(seed); used=set()
def name():
 while True:
  n=''.join(rng.choice('abcdefghijklmnopqrstuvwxyz') for _ in range(8))
  if n not in used:used.add(n);return n
def ask(n):return f'seal {n} =>'
cases=[]; fx=[]
for hops in (1,2,3):
 for i in range(128):
  chains=[[name() for _ in range(hops)] for _ in range(2)]
  side=i%2; order=list(range(2*hops));rng.shuffle(order);first=i//2%2
  if order.index(hops*side+hops-1)>order.index(hops*(1-side)+hops-1) and first:
   t=order.index(hops*side+hops-1);u=order.index(hops*(1-side)+hops-1);order[t],order[u]=order[u],order[t]
  if order.index(hops*side+hops-1)<order.index(hops*(1-side)+hops-1) and not first:
   t=order.index(hops*side+hops-1);u=order.index(hops*(1-side)+hops-1);order[t],order[u]=order[u],order[t]
  for flip in (0,1):
   y=L[flip^((i//4)%2)]
   records=[]
   for j,cp in enumerate(chains):
    records.extend([f'link {x} -> {z}' for x,z in zip(cp,cp[1:])])
    records.append(ask(cp[-1])+chr(y if j==side else A+B-y))
   prefix='\n'.join(records[t] for t in order)+'\n\n'; prompt=ask(chains[side][0])
   cases.append((hops,prefix,prompt,y))
 assert sum(x[3]==A for x in cases if x[0]==hops)==128
assert all(cases[i][2]==cases[i+1][2] and cases[i][3]!=cases[i+1][3] for i in range(0,len(cases),2))
frozen=hashlib.sha256(json.dumps(cases,separators=(',',':')).encode()).hexdigest()
print('frozen fixture',frozen,flush=True)
def oracle(prefix,prompt):
 edges={}; answers={}
 for line in prefix.strip().splitlines():
  if line.startswith('link '):
   x,y=line[5:].split(' -> ');edges[x]=y
  else:
   x,y=line[5:].split(' =>');answers[x]=ord(y)
 x=prompt[5:-3]
 while x in edges:x=edges[x]
 return answers[x]
def mid(arg):return max(L,key=arg.__getitem__),max(range(256),key=arg.__getitem__)
methods=('always_A','nearest_seal','native_only','stock_retrieval','sparse_soft_default','grammar_reference')
res={m:{i:collections.Counter() for i in (1,2,3)} for m in methods}; timings=collections.defaultdict(list); prev={}; pair_count={m:[0,0,0] for m in methods}
for j,(h,p,q,y) in enumerate(cases):
 qb=q.encode();buf=(p+q).encode(); count8=(tables[8].get(int.from_bytes(qb[-8:],'big')) or (0,0,None))[0]
 for m in methods[j%len(methods):]+methods[:j%len(methods)]:
  t0=time.perf_counter_ns(); meta={}
  if m=='always_A':v=w=A
  elif m=='nearest_seal':v=w=ord(re.findall(r'=>[(AB)]',p)[-1][-1])
  elif m=='grammar_reference':v=w=oracle(p,q)
  elif m=='native_only':v,w=mid(c.predict_base(qb))
  else:
   base=c.predict_base(qb)
   pred,meta=c.predict_at(buf,len(buf),base_p=base)
   if m=='sparse_soft_default' and count8<=3:
    pred=[x**.65 for x in pred];z=sum(pred);pred=[x/z for x in pred]
   v,w=mid(pred)
  timings[m].append((time.perf_counter_ns()-t0)/1000)
  k=res[m][h];k['n']+=1;k['forced']+=v==y;k['full']+=w==y;k['valid_full']+=w in L
  k['retrieved']+=bool(meta.get('retrieval'));k['rare_order8']+=count8<=3
  if j%2==0:prev[m]=v==y
  else:pair_count[m][h-1]+=int(prev[m] and v==y)
assert all(res['always_A'][i]['forced']==res['nearest_seal'][i]['forced']==128 for i in (1,2,3))
assert all(res['grammar_reference'][i]['full']==256 for i in (1,2,3))
assert all(res['stock_retrieval'][i]['retrieved']==(256 if i==1 else 0) for i in (1,2,3))
def idx(z):return round(100*sum(x['forced']+x['full'] for x in z.values())/(2*len(cases)),6)
index={m:idx(res[m]) for m in methods}
out=dict(seed=seed,fixture_sha=frozen,runner_sha=sha(__file__),source_sha=sha(args.source),checkpoint_sha=sha(args.checkpoint),cases=len(cases),independent_graphs=384,balanced_per_tier={'A':128,'B':128},counts=res,both_counterfactuals_correct_forced=pair_count,index_definition='equal weight exact one-byte and forced A/B accuracy, equal weight over 3 tiers',index=index,rank=sorted(index,key=lambda m:(-index[m],m)),median_us={m:round(statistics.median(t),3) for m,t in timings.items()},p95_us={m:round(statistics.quantiles(t,n=20)[18],3) for m,t in timings.items()},temperature='normalise p**.65 after stock causal retrieval when native order-8 count <=3')
with open(args.output,'x') as f:json.dump(out,f,indent=2,sort_keys=True)
print(json.dumps(out),flush=True)
