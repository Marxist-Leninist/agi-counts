"""Read-only one-observation study for AGI Counts 6.2B with Discount 32 Plus.
No write to the checkpoint. Each association contributes only its answer transition.
Point COUNTS_VENDOR at the frozen Plus runtime bundle, and COUNTS_ROOT at the trained files.
"""
import collections, hashlib, json, math, os, random, resource, struct, sys, time
from pathlib import Path
from collections import Counter,defaultdict
import zstandard as zs
vendor=Path(os.environ['COUNTS_VENDOR']).resolve()
data=Path(os.environ['COUNTS_ROOT']).resolve()
sys.path.insert(0,str(vendor))
from discount_plus import Plus,NAME
from runtime6200 import SHORT_NAME,LONG_NAME

def sha(b):return hashlib.sha256(b).hexdigest()
def source(k):return f'File ZX{k}, code:'
def cases(k,d):
    # First line is a replay. All variants share the same target.
    return {
       'replay':source(k),
       'paraphrase':f'Which number belongs to ZX{k}?',
       'distant':f'Find ZX{k} in the register. Give just the three digits stored there, with no extra explanation. Number:',
       'distractor_first':f'Ignore ZX{d}. Return the answer for ZX{k}. Number:',
       'distractor_last':f'Return the answer for ZX{k}. Ignore ZX{d}. Number:',
    }

class Overlay(Plus):
    def stage(self,key):
        base=super().stage(key)
        if self.strength==0 or key not in self.delta:return base
        if (self.strength,key) in self.staged:return self.staged[self.strength,key]
        row,n,_,_,_=base
        inc=self.delta[key]
        merged=row.copy()
        for j,c in inc.items():merged[j]=merged.get(j,0)+self.strength*c
        lead=sorted(merged,key=merged.get,reverse=True)[:129]
        limit=merged[lead.pop()] if len(lead)==129 else 0
        stage=(merged,n+self.strength*sum(inc.values()),len(merged),lead,limit)
        self.staged[self.strength,key]=stage
        return stage
    def prior(self,j):
        if not self.strength:return super().prior(j)
        return (self.m.uni[j]+self.alpha+self.strength*self.unis[j])/(self.n+self.alpha*self.v+self.strength*self.facts)
    def bind(self,pairs):
        self.delta=defaultdict(Counter);self.unis=Counter()
        self.staged={};self.facts=len(pairs)
        self.strength=0
        for ctx,y in pairs:
            self.unis[y]+=1
            for k in range(1,min(8,len(ctx))+1):self.delta[tuple(ctx[-k:][::-1])][y]+=1
        # Keep the Plus upper bound exact even if a modified unigram crosses ranks.
        self.orders={0:self.native_order}
        for strength in (1,64):
            self.strength=strength
            self.orders[strength]=sorted(self.native_order,key=lambda j:(-self.prior(j),j))
        self.strength=0
        self.order=self.native_order
    def pick(self,ctx,weights,y,strength,check=False):
        self.strength=strength
        self.order=self.orders[strength]
        res=self.top(ctx,NAME,weights,set(self.stop),{},1.,k=1,verify=check)
        p=self.probability(ctx,weights,y)
        assert 0<p<=1
        return dict(token=res[0][0],correct=res[0][0]==y,p=p)
    def feature(self,ctx):
        assert self.ask('R')=='ready'
        assert self.ask('A '+' '.join(map(str,ctx)))=='ready'
        return self.features('P',4096)[0]

def pack(pairs):
    return b''.join(struct.pack('<B'+str(len(ctx)+1)+'I',len(ctx),*ctx,y) for ctx,y in pairs)
def unpack(b):
    pos=0;items=[]
    while pos<len(b):
        n=b[pos];pos+=1
        row=struct.unpack_from('<'+str(n+1)+'I',b,pos)
        items.append((list(row[:-1]),row[-1]));pos+=4*(n+1)
    assert pos==len(b)
    return items
def sizes(pairs):
    b=pack(pairs);z=zs.ZstdCompressor(level=6).compress(b)
    assert unpack(zs.ZstdDecompressor().decompress(z))==pairs
    return dict(facts=len(pairs),packed=len(b),zstd6=len(z))
def run():
    start=time.perf_counter()
    assert (data/SHORT_NAME).stat().st_size==42452251279
    assert sha((data/LONG_NAME).read_bytes())=='37628773bb389aaca249061ad58c5e701257369477c1cf3773b26c0f090be769'
    r=Overlay(data,vendor/'causal6200',cache_entries=550000)
    r.native_order=r.order
    try:
        assert r.n==r.m.h[2]==6200000000 and (r.factor,r.router,r.history)==(16.,1.,.05)
        encode=r.enc.encode_ordinary
        rng=random.Random(861899)
        ids=rng.sample(range(100,500),64)
        values=rng.sample(range(600,1000),len(ids))
        pairs=[]
        for key,val in zip(ids,values):
            ctx=encode(source(key)); a=encode(str(val))
            assert len(a)==1 and encode(source(key)+str(val))==ctx+a
            assert a[0] not in ctx
            pairs.append((ctx,a[0]))
        # Both controls read the same ordered examples. No test questions are written into memory.
        size=[sizes(pairs[:n]) for n in (1,2,4,8,16,32,64)]
        pr=dict(model_entries=r.m.h[2],profile=[r.factor,r.router,r.history],source_sha256=sha(Path(__file__).read_bytes()),
                durations='Wall time includes data construction and evaluation, excluding transfer.',
                input_hash=sha(pack(pairs)),storage=size,
                vendor_hashes={n:sha((vendor/n).read_bytes()) for n in ['discount_plus.py','runtime6200.py','exact_short.py','causal6200','profile.json']})
        print('Started',json.dumps(pr),flush=True)
        r.bind(pairs)
        rows=[]
        for i,(key,(mem,y)) in enumerate(zip(ids,pairs)):
            decoy=ids[(i+31)%len(ids)]
            for category,prompt in cases(key,decoy).items():
                ctx=encode(prompt);w=r.feature(ctx)
                assert y not in ctx
                rec=dict(case=i,kind=category,query=ctx,prompt=prompt,observed=mem,target=y,prior=r.prior(y) if not r.strength else Plus.prior(r,y),n_router=len(w))
                for method,strength in [('base',0),('once',1),('weighted',64)]:
                    rec[method]=r.pick(ctx,w,y,strength,check=(i==0 and category=='replay'))
                # Sanity check overlay on the full-vocabulary output by a separate merge path.
                if i<2:
                    for strength in (1,64):
                        r.strength=strength
                        p=(r.m.uni[y]+r.alpha+strength*r.unis[y])/(r.n+r.alpha*r.v+strength*len(pairs))
                        for k in range(1,min(8,len(ctx))+1):
                            sk=tuple(ctx[-k:][::-1])
                            row=Counter(r.group(k,sk))
                            for token,c in r.delta.get(sk,{}).items():row[token]+=strength*c
                            if row:
                                tau=min(2048,max(1,16*math.sqrt(len(row))))
                                p=(max(0.,row[y]-.75)+(tau+.75*len(row))*p)/(sum(row.values())+tau)
                        p=.95*(p+w.get(y,0.))/(1+sum(w.values()))+.05*ctx.count(y)/len(ctx)
                        assert abs(p-rec['once' if strength==1 else 'weighted']['p'])<1e-12
                rows.append(rec)
            if (i+1)%8==0:print('records',i+1,'seconds',round(time.perf_counter()-start,2),flush=True)
        assert len({tuple(v['query'][-8:]) for v in rows if v['kind']=='distant'})==1
        assert len({v['target'] for v in rows})==64 and len(rows)==320
        pr.update(seconds=time.perf_counter()-start,python_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,rows=rows)
        Path('native.json.tmp').write_text(json.dumps(pr,separators=(',',':')))
        Path('native.json.tmp').replace('native.json')
        print('done',sha(Path('native.json').read_bytes()),len(rows),flush=True)
    finally:
        r.proc.terminate();r.proc.wait(timeout=5);r.m.close()
if __name__=='__main__':run()
