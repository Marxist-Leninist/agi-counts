"""Common short and long workload, before and after the SG deployment."""
import hashlib,json,statistics,subprocess,sys,time
from pathlib import Path
from tokenizers import Tokenizer
model,tokenizer,old_short,new_short,old_long,new_long=sys.argv[1:]
sha=lambda buf:hashlib.sha256(buf).hexdigest()
tok=Tokenizer.from_file(tokenizer)
enc=lambda s:tok.encode(s,add_special_tokens=False).ids
ids=lambda x:','.join(map(str,x))
pre=enc('<|begin_of_text|>')+enc('<|start_header_id|>user<|end_header_id|>\n\n')
post=enc('<|eot_id|>')+enc('<|start_header_id|>assistant<|end_header_id|>\n\n')
samples=[('hi',77,8),('What is a prime number?',1,32),('Hello there',2147483646,64),
         ('A red bus 🚌',785,96),('Give an example of an algorithm.',19,128)]
for n in (256,512):
    samples.extend([('hi',77,n),('Why is snow bright at night?',77,n),
                    ('Write Python to reverse a list.',128,n)])
samples.extend([('Hello',1,257),('Echo!',2147483646,384)])
cases=[]
for i,(msg,seed,n) in enumerate(samples):
    x=enc(msg)
    args=[model,'buckets.idx','100000000',ids(x),ids(pre+x+post),str(n),str(seed),'4','reply-start-prior.bin']
    pair=[('previous',old_short),('block128',new_short)]
    if n>256:
        args.append('fence-index.bin')
        pair=[('previous',old_long),('block128',new_long)]
    out=[]
    elapsed={}
    for name,binary in (pair if i%2 else reversed(pair)):
        start=time.perf_counter_ns()
        r=subprocess.run([binary,*args],check=True,timeout=45,capture_output=True)
        elapsed[name]=(time.perf_counter_ns()-start)/1e6
        assert len(r.stdout.splitlines())==n
        out.append(r.stdout)
    assert out[0]==out[1],i
    cases.append(dict(n=n,seed=seed,ids_sha256=sha(out[0]),ms=elapsed))
    print(i,n,elapsed,flush=True)
total=sum(c['n'] for c in cases)
summary={}
for key in elapsed:
    t=total*1000/sum(c['ms'][key] for c in cases)
    summary[key]=dict(native_tokens_per_second=t,median_ms_by_length={n:statistics.median(c['ms'][key] for c in cases if c['n']==n) for n in (256,512)})
best=max(x['native_tokens_per_second'] for x in summary.values())
for x in summary.values():
    x['combined_index']=round(100*x['native_tokens_per_second']/best,2)
receipt=dict(matched_ids=total,summary=summary,sha256={name:sha(Path(p).read_bytes()) for name,p in zip(['previous_short','block_short','previous_long','block_long'],sys.argv[3:])},cases=cases)
Path('paired.json').write_text(json.dumps(receipt,indent=2)+'\n')
