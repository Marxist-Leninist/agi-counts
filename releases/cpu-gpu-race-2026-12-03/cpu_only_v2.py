import argparse,hashlib,json,random,statistics,sys,time
from pathlib import Path
parser=argparse.ArgumentParser();parser.add_argument('--release',required=True);parser.add_argument('--corpus',required=True);parser.add_argument('--checkpoint',required=True);x=parser.parse_args()
sys.path.insert(0,'..');sys.path.insert(0,x.release)
import counts
from cpu_anchor import anchor as v1
from cpu_anchor_v2 import anchor as v2
from reference_anchor import anchor as py
data=Path(x.corpus).read_bytes()
assert hashlib.sha256(data).hexdigest()=='86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
with open(x.checkpoint,'rb') as f:
 assert hashlib.file_digest(f,'sha256').hexdigest()=='b8268e21d73884ef4dd15c38a99515051020af6857ddc1b7e9f159372eaaf04c'
m=counts.Counts.load(x.checkpoint);rng=random.Random(583923);result=[]
arms=[py,v1,v2]
names=['python_anchor','native_simd_v1','native_simd_sparse_v2']
for n in [1024,16384,65536,262144]:
    raw=[[] for a in arms]; full=[[] for a in arms]; 
    for i in range(96):
        e=rng.randrange(524288+n,len(data)+1);p=data[e-n:e]
        for rep in range(6):
            observed=[]
            for j in [(i+rep+k)%3 for k in range(3)]:
                t=time.perf_counter_ns();o=arms[j](p);raw[j].append((time.perf_counter_ns()-t)/1000);observed.append(o)
            assert observed[0]==observed[1]==observed[2]
        if i%6==0:
            observed=[]
            for j in [(i//6+k)%3 for k in range(3)]:
                counts.retrieval_followers=arms[j]
                t=time.perf_counter_ns();o=counts.generate(m,p,32,counts.DEFAULT_MODE,500+i);full[j].append((time.perf_counter_ns()-t)/1e6);observed.append(o)
            assert observed[0]==observed[1]==observed[2]
    result.append(dict(context=n,raw_us=dict(zip(names,map(statistics.median,raw))),gen_ms=dict(zip(names,map(statistics.median,full))),exact_requests=len(full[0])))
print(json.dumps(result))
