from pathlib import Path
from tokenizers import Tokenizer
import sys,os,json,time,subprocess,hashlib
root=Path(__file__).resolve().parents[1]
tok=Tokenizer.from_file(str(root/'corpus/qwen-tokenizer.json'))
def encode(x):return tok.encode(x,add_special_tokens=False).ids
def arg(xs):return ','.join(map(str,xs))
pre=encode('<|begin_of_text|>')+encode('<|start_header_id|>user<|end_header_id|>\n\n')
post=encode('<|eot_id|>')+encode('<|start_header_id|>assistant<|end_header_id|>\n\n')
probes=["Why does fresh snow make a street look brighter at night?","Write a short Python function that reverses a list.","I planted basil yesterday. What should I check first if it wilts?"]
if len(sys.argv)>1:probes=sys.argv[1:]
for n,txt in enumerate(probes):
 ids=encode(txt)
 t=time.monotonic()
 r=subprocess.run([str(root/'decode/counts'),str(root/'production/100m.ckpt'),str(root/'production/buckets.idx'),'100000000',arg(ids),arg(pre+ids+post),'32','77','4'],timeout=28,check=True,capture_output=True,text=True)
 out=list(map(int,r.stdout.splitlines()))
 assert len(out)==32 and max(out)<tok.get_vocab_size()
 val=tok.decode(out,skip_special_tokens=False)
 print(json.dumps(dict(case=n+1,seconds=round(time.monotonic()-t,4),ids_sha256=hashlib.sha256(r.stdout.encode()).hexdigest(),text=val),ensure_ascii=False),flush=True)
