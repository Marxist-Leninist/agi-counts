"""Use the exact CLI of the 512-token SG worker plus a 256-token prefix check."""
import hashlib,json,statistics,subprocess,sys,time
from pathlib import Path
from tokenizers import Tokenizer
model,tokenizer,ref,current,release=sys.argv[1:]
sha=lambda buf:hashlib.sha256(buf).hexdigest()
tok=Tokenizer.from_file(tokenizer)
enc=lambda s:tok.encode(s,add_special_tokens=False).ids
ids=lambda x:','.join(map(str,x))
pre=enc('<|begin_of_text|>')+enc('<|start_header_id|>user<|end_header_id|>\n\n')
post=enc('<|eot_id|>')+enc('<|start_header_id|>assistant<|end_header_id|>\n\n')
cases=[]
for i,(message,seed,n) in enumerate([('Hello',1,257),('hi',77,512),('Why is snow bright at night?',77,512),('Write Python to reverse a list.',128,512),('Echo!',2147483646,384)]):
    user=enc(message)
    prefix=[model,'buckets.idx','100000000',ids(user),ids(pre+user+post)]
    def run(binary,k,aux):
        t=time.perf_counter_ns()
        out=subprocess.run([binary,*prefix,str(k),str(seed),'4','reply-start-prior.bin',*aux],
                           timeout=35,capture_output=True,check=True).stdout
        ms=(time.perf_counter_ns()-t)/1e6
        assert len(out.splitlines())==k
        return out,ms
    versions=[('prior_long',ref),('block_long',release)]
    times={}
    outputs=[]
    for name,binary in (versions if i%2 else reversed(versions)):
        out,ms=run(binary,n,['fence-index.bin'])
        outputs.append(out)
        times[name]=ms
    assert outputs[0]==outputs[1]
    assert outputs[0].splitlines()[:256]==run(current,256,[])[0].splitlines()
    cases.append(dict(n=n,seed=seed,ids_sha256=sha(outputs[0]),ms=times))
    print(i,n,times,flush=True)
total=sum(c['n'] for c in cases)
rates={k:total*1000/sum(c['ms'][k] for c in cases) for k in times}
result=dict(ids_equal=total,short_prefixes_equal=256*len(cases),binaries={k:sha(Path(v).read_bytes()) for k,v in versions},current_short=sha(Path(current).read_bytes()),aggregate_tps=rates,median_512_ms={k:statistics.median(c['ms'][k] for c in cases if c['n']==512) for k in times},cases=cases)
Path('long-checks.json').write_text(json.dumps(result,indent=2)+'\n')
