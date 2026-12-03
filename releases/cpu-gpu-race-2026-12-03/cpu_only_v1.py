import argparse,hashlib,json,random,statistics,sys,time
from pathlib import Path
parser=argparse.ArgumentParser(); parser.add_argument('--release',required=True); parser.add_argument('--corpus',required=True); parser.add_argument('--checkpoint',required=True); args=parser.parse_args()
sys.path.insert(0,args.release)
from reference_anchor import anchor as py,baseline
from cpu_anchor import anchor as native
import counts
rng=random.Random(1553)
data=Path(args.corpus).read_bytes()
assert hashlib.sha256(data).hexdigest()=='86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
p=args.checkpoint
with open(p,'rb') as f:
 assert hashlib.file_digest(f,'sha256').hexdigest()=='b8268e21d73884ef4dd15c38a99515051020af6857ddc1b7e9f159372eaaf04c'
m=counts.Counts.load(p)
def now():return time.perf_counter_ns()
case=0
for i in range(600):
 n=rng.randrange(0,3000); a=rng.choice((1,2,3,5,16,256))
 b=bytes(rng.randrange(a) for _ in range(n))
 if i%3==0:b=b+(b[-32:] or b'x')+b'+'
 if i%3==1:b=b+(b[-40:] or b'x')+b'X'+(b[-40:] or b'x')
 assert native(b)==baseline(b)==py(b),i
 assert native(bytearray(b))==native(b),i
 case+=1
out=[]
for n in (1024,16384,65536,262144):
 samples=[]
 for i in range(48):
   k=rng.randrange(524288+n,len(data)+1)
   b=data[k-n:k]
   assert native(b)==py(b)==baseline(b)
   samples.append(b); case+=1
 modes=(baseline,py,native)
 raw=[[],[],[]]
 for rep in range(6):
   order=[(rep+x)%3 for x in range(3)]
   for b in samples:
     for x in order:
       start=now();modes[x](b);raw[x].append((now()-start)/1000)
 warm=[[],[],[]]; digest=hashlib.sha256()
 for i,b in enumerate(samples[:15]):
   seed=481190+i
   order=[(i+x)%3 for x in range(3)]
   results=[]
   for x in order:
     counts.retrieval_followers=modes[x]
     start=now();ans=counts.generate(m,b,32,counts.DEFAULT_MODE,seed)
     warm[x].append((now()-start)/1e6);results.append(ans)
   assert results[0]==results[1]==results[2]
   digest.update(results[0])
 out.append(dict(n=n,raw_median_us=dict(zip(('original','python_anchor','native_simd'),map(statistics.median,raw))),generate_median_ms=dict(zip(('original','python_anchor','native_simd'),map(statistics.median,warm))),requests=len(warm[0]),digest=digest.hexdigest()))
result=dict(context_rows=out,exact_lookup_cases=case,exact_generated_requests=60,model_load_included=False,compiler='cc -O3 -Wall -Wextra -Werror -shared -fPIC',scope='one CPU thread, no deployment, warm model, matched seeded outputs')
Path('result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
