import argparse,ctypes as C, hashlib,json,random,statistics,time
from collections import Counter
from pathlib import Path
import counts
orig=counts.retrieval_followers

def anchor(p):
    n=len(p)
    if n<10:return Counter(),0
    needle=p[-9:];found=p.find(needle,0,n-1);best=8; followers=Counter(); seen=0
    while found>=0:
        end=found+9; seen+=1
        if seen>48:return orig(p)
        upper=min(end,32); initial=max(9,best)
        if upper>=best and p[end-initial:end]==p[n-initial:]:
            lo,hi=initial,upper
            while lo<hi:
                m=(lo+hi+1)//2
                if p[end-m:end]==p[n-m:]:lo=m
                else:hi=m-1
            if lo>best: best=lo; followers.clear()
            followers[p[end]]+=1
        found=p.find(needle,found+1,n-1)
    return followers,best if followers else 0

def ck(r):
    if r:raise RuntimeError(f'CUDA status {r}')
class CUDA:
    def __init__(self,name):
        self.lib=C.CDLL(name); self.h=C.c_void_p()
        signatures={'init':[C.POINTER(C.c_void_p),C.c_int],'prefix':[C.c_void_p,C.c_char_p,C.c_int],'append':[C.c_void_p,C.c_int],'query':[C.c_void_p,C.POINTER(C.c_int)],'destroy':[C.c_void_p]}
        for k,args in signatures.items():
            f=getattr(self.lib,k);f.argtypes=args;f.restype=C.c_int
        ck(self.lib.init(C.byref(self.h),1048576))
        self.buf=(C.c_int*257)()
    def prefix(self,p): ck(self.lib.prefix(self.h,p,len(p)))
    def append(self,b): ck(self.lib.append(self.h,b))
    def query(self,_=None):
        ck(self.lib.query(self.h,self.buf))
        return Counter({i:int(c) for i,c in enumerate(self.buf[:256]) if c}),int(self.buf[256])
    def close(self):ck(self.lib.destroy(self.h))

class SparseCUDA(CUDA):
    def __init__(self,name):
        super().__init__(name)
        self.lib.query_sparse.argtypes=[C.c_void_p,C.POINTER(C.c_int),C.POINTER(C.c_int),C.POINTER(C.c_int)]
        self.lib.query_sparse.restype=C.c_int
        self.bytes=(C.c_int*256)();self.freq=(C.c_int*256)();self.meta=(C.c_int*2)()
    def query(self,_=None):
        ck(self.lib.query_sparse(self.h,self.bytes,self.freq,self.meta))
        length,n=self.meta
        return Counter(dict(zip(self.bytes[:n],self.freq[:n]))),int(length)

def run():
    ap=argparse.ArgumentParser();ap.add_argument('--receipt',default='round1.json');ap.add_argument('--with-simd',action='store_true');ap.add_argument('--cuda',default='./retrieval.so');a=ap.parse_args()
    data=Path('input.txt').read_bytes();assert hashlib.sha256(data).hexdigest()=='86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
    with open('model.cnt1','rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='b8268e21d73884ef4dd15c38a99515051020af6857ddc1b7e9f159372eaaf04c'
    model=counts.Counts.load('model.cnt1');g=CUDA(a.cuda);g2=CUDA('./retrieval_v2.so');g3=SparseCUDA('./retrieval_v3.so')
    rng=random.Random(481190);checked=0
    for p in [b'',b'a'*25000,b'123456789x123456789',b'abcdefghijk'*3000]+[bytes(rng.randrange(k) for _ in range(180+i)) for i in range(120) for k in (2,11,256)]:
        g.prefix(p);g2.prefix(p);g3.prefix(p);assert orig(p)==anchor(p)==g.query()==g2.query()==g3.query()
        for t in range(3):
            z=(t*11+len(p))&255;p+=bytes([z]);g.append(z);g2.append(z);g3.append(z);assert orig(p)==g.query()==g2.query()==g3.query()
        checked+=4
    fns={'cpu_stock':orig,'cpu_anchor':anchor,'cuda_exact':g.query}
    from cpu_anchor import anchor as simd1
    from cpu_anchor_v2 import anchor as simd2
    fns.update(cpu_sse2=simd1,cpu_avx2=simd2,cuda_fused=g2.query,cuda_sparse=g3.query)
    devices={'cuda_exact':g,'cuda_fused':g2,'cuda_sparse':g3}
    for i in range(160):
        p=data[700000+i:701500+2*i]
        assert orig(p)==simd1(p)==simd2(p)
    keys=list(fns)
    def gen(p,seed,key):
        counts.retrieval_followers=fns[key];rng=random.Random(seed)
        t=time.perf_counter_ns();buf=bytearray(p); output=bytearray()
        if key in devices: devices[key].prefix(p)
        for i in range(32):
            dist=model.predict(buf,counts.DEFAULT_MODE)
            b=rng.choices(range(256),weights=dist,k=1)[0]
            output.append(b);buf.append(b)
            if key in devices and i<31:devices[key].append(b)
        return (time.perf_counter_ns()-t)/1e6,bytes(output)
    results=[]
    for n in [1024,16384,65536,262144,524288]:
        parts=[]
        for _ in range(12):
            end=rng.randrange(524288+n,len(data)+1);parts.append((data[end-n:end],rng.randrange(2**32)))
        for k in keys:gen(*parts[0],k)
        out={k:[] for k in keys};correct=[]
        for i,(p,seed) in enumerate(parts):
            order=keys[i%len(keys):]+keys[:i%len(keys)]
            if i%2:order=order[::-1]
            rows={k:gen(p,seed,k) for k in order}
            assert len({v[1] for v in rows.values()})==1,(n,i)
            correct.append(rows[keys[0]][1])
            for k,(ms,_) in rows.items():out[k].append(ms)
        med={k:statistics.median(v) for k,v in out.items()}
        results.append(dict(context=n,paired=12,bytes_per_request=32,ms_median=med,ms_p90={k:sorted(v)[10] for k,v in out.items()},sha256=hashlib.sha256(b''.join(correct)).hexdigest()))
    score={k:100*(__import__('math').prod(min(row['ms_median'].values())/row['ms_median'][k] for row in results)**(1/len(results))) for k in keys}
    g.close();g2.close();g3.close()
    report=dict(scope='warm single-request generation including input transfer and output collection; device initialization/load excluded',parity_component_cases=checked,exact_requests=60,results=results,index=sorted(score.items(),key=lambda x:-x[1]),versions={'python':__import__('sys').version.split()[0],'gpu':'GTX 1660 SUPER; CUDA SM75'})
    Path(a.receipt).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if __name__=='__main__':run()
