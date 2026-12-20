"""Paired native decode benchmark. No network or saved prompts from users."""
import hashlib,json,pathlib,statistics,subprocess,sys,time
from tokenizers import Tokenizer
def sha(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    ckpt,index,prior,tokenizer,*bins=sys.argv[1:]
    keys=['deployed','positional_O3','block_baseline','block_O3']
    assert len(bins)==len(keys)
    paths=dict(zip(keys,bins))
    assert sha(tokenizer)=='c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'
    tok=Tokenizer.from_file(tokenizer)
    vocabulary_size=tok.get_vocab_size()
    enc=lambda s:tok.encode(s,add_special_tokens=False).ids
    ids=lambda x:','.join(map(str,x))
    pre=enc('<|begin_of_text|>')+enc('<|start_header_id|>user<|end_header_id|>\n\n')
    post=enc('<|eot_id|>')+enc('<|start_header_id|>assistant<|end_header_id|>\n\n')
    checks=[('hi',77,8,1),('What is a prime number?',1,32,0),
        ('Where did it go?',0,32,1),('Hello there',2147483646,32,1),
        ('Explain snow.',88,32,0),('Who wrote Hamlet?',610,64,1),
        ('A red bus 🚌',785,64,0),('What is 2 + 3?',76,96,1),
        ('Give an example of an algorithm.',19,128,1),('hi',77,256,1),
        ('Why is snow bright at night?',77,256,1),('Write Python to reverse a list.',128,256,1)]
    details=[]
    for i,(msg,seed,n,opening) in enumerate(checks):
        x=enc(msg)
        args=[ckpt,index,'100000000',ids(x),ids(pre+x+post),str(n),str(seed),'4']+([prior] if opening else [])
        durations={}
        baseline=None
        for key in keys[i%4:]+keys[:i%4]:
            t=time.perf_counter_ns()
            r=subprocess.run([paths[key],*args],capture_output=True,timeout=50,check=True)
            durations[key]=(time.perf_counter_ns()-t)/1e6
            output=list(map(int,r.stdout.splitlines()))
            assert len(output)==n and all(0<=j<vocabulary_size for j in output)
            if baseline is None: baseline=r.stdout
            assert r.stdout==baseline,(key,i)
        details.append(dict(case=i+1,seed=seed,opening=bool(opening),n=n,token_sha256=hashlib.sha256(baseline).hexdigest(),ms=durations))
        print(i+1,n,durations,flush=True)
    total=sum(r['n'] for r in details)
    med={key:statistics.median(r['ms'][key] for r in details if r['n']==256) for key in keys}
    rates={key:total*1000/sum(r['ms'][key] for r in details) for key in keys}
    receipt=dict(equal_ids_per_decoder=total,binary_sha256={k:sha(v) for k,v in paths.items()},index=sha(index),blocks=sha(index+'.blocks'),checkpoint=pathlib.Path(index).read_bytes()[8:40].hex(),prior=sha(prior),median_256_ms=med,aggregate_ids_per_second=rates,combined_index={k:round(v/max(rates.values())*100,2) for k,v in rates.items()},cases=details)
    pathlib.Path('comparison.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(total,med,rates)
if __name__=='__main__': main()
