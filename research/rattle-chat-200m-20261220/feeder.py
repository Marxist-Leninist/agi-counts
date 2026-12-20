"""Only input preparation is Python; all count update/ranking is native Rattle."""
import hashlib, json, os, pathlib, struct, sys, time
from array import array
import pyarrow.parquet as pq
from tokenizers import Tokenizer
P=pathlib.Path.cwd()
repo='HuggingFaceTB/smoltalk'
rev='5feaf2fd3ffca7c237fc38d1861bc30365d48ffa'
shas=[
 '512cb90bf3c8a6772e97c43977d10177b2726118a107eaf8de4797a604e09df8',
 'abd9a7addee6a33448a887dfa8f2d405f3ad5ad25ed7a87b6bbebdce1232d0ab',
 'f4271506f5ece9c1c1a5bcbaa9c5a39c7334be6830a2a25c1597985578751172',
 '397604789df6e8c874a542a5f71db65838e829bdf0d61eeafeb119fed80bf517',
 'f270bf6178b6f157907ff267cd7fe7f175513eeda5340b5cf7dbb439faaa3bae',
 'da97a3af7cff06a6f29f7f3791cc319b2c31a1795d74cf22d9abf1a074bf31c7',
]
def sha(p):
 with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def wait(p):
 deadline=time.monotonic()+600
 while not p.is_file():
  if time.monotonic()>deadline:raise FileNotFoundError(p)
  time.sleep(2)
def atomic(p,extra):
 temp=p.with_suffix(p.suffix+'.tmp')
 with temp.open('w') as f:
  json.dump(extra,f,sort_keys=True); f.flush(); os.fsync(f.fileno())
 os.replace(temp,p)
def main():
 target=int(sys.argv[1]); out=P/sys.argv[2]
 assert target>0 and target<=600000000 and not out.exists()
 at=P/'corpus'/'qwen-tokenizer.json'; wait(at)
 if sha(at)!="c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539":raise ValueError("tokenizer hash mismatch")
 tokenizer=Tokenizer.from_file(str(at)); token_cap=262143
 assert tokenizer.get_vocab_size()<token_cap
 fixed=['<|begin_of_text|>','<|start_header_id|>user<|end_header_id|>\n\n',
 '<|start_header_id|>assistant<|end_header_id|>\n\n','<|eot_id|>']
 enc=[x.ids for x in tokenizer.encode_batch(fixed,add_special_tokens=False)]
 assert max(x for y in enc for x in y)<token_cap and all(y for y in enc)
 assert all(tokenizer.decode(x,skip_special_tokens=False)==s for x,s in zip(enc,fixed))
 actual=raw=rows=filtered=dups=hold=0; seen=set(); used=[]
 raw_digest=hashlib.sha256(); hold_path=out.with_suffix('.holdout.jsonl')
 pending=out.with_suffix(out.suffix+'.partial')
 with pending.open('xb',buffering=2**20) as f,hold_path.open('x') as hf:
  for idx,expected in enumerate(shas):
   part=P/'corpus'/f'train-{idx:05d}-of-00006.parquet'
   wait(part); assert sha(part)==expected,part
   used.append({'file':part.name,'sha256':expected})
   for batch in pq.ParquetFile(part).iter_batches(columns=['messages'],batch_size=96):
    picked=[]
    for vals in batch.column(0).to_pylist():
     roles=['user' if i%2==0 else 'assistant' for i in range(len(vals or []))]
     if not vals or len(vals)%2 or len(vals)>20 or any(not isinstance(x.get('content'),str) or not x['content'] or x['role']!=r for x,r in zip(vals,roles)):
      filtered+=1;continue
     if any(any(marker in x['content'] for marker in ('<|begin_of_text|>','<|start_header_id|>','<|end_header_id|>','<|eot_id|>')) for x in vals):
      filtered+=1;continue
     b=json.dumps(vals,ensure_ascii=False,separators=(',',':')).encode()
     key=hashlib.sha256(b).digest()
     if key in seen: dups+=1;continue
     seen.add(key)
     if int.from_bytes(key[:8],'big')%100==0:
      hold+=1
      if hold<=512:hf.write(b.decode()+'\n')
      continue
     picked.append(vals)
    texts=[x['content'] for doc in picked for x in doc]
    bodies=iter(tokenizer.encode_batch(texts,add_special_tokens=False))
    for doc in picked:
     frame=array('I',enc[0]);n=0;docraw=[fixed[0]]
     for x in doc:
      role=1 if x['role']=='user' else 2
      text=x['content']; ids=next(bodies).ids
      assert all(0<=i<token_cap for i in ids)
      n+=len(ids); frame.extend(enc[role]); frame.extend(i|(role<<18) for i in ids); frame.extend(enc[-1])
      docraw.extend((fixed[role],text,fixed[-1]))
     if len(frame)>65536: filtered+=1;continue
     assert frame.itemsize==4 and sys.byteorder=='little'
     f.write(struct.pack('<I',len(frame)));f.write(frame.tobytes())
     actual+=n;raw+=len(frame);rows+=1
     raw_digest.update(''.join(docraw).encode())
     if actual>=target:break
    if rows and rows%10000<96:
     print(f'rows={rows} generated_content_tokens={actual} all_tokens={raw}',flush=True)
    if actual>=target:break
   print(f'file={part.name} rows={rows} generated_content_tokens={actual} all_tokens={raw}',flush=True)
   if actual>=target:break
  if actual<target:raise RuntimeError(f'Insufficient exact generated tokens: {actual} of {target}')
  f.flush();os.fsync(f.fileno());hf.flush();os.fsync(hf.fileno())
 os.replace(pending,out)
 manifest=dict(repo=repo,revision=rev,subset='smol-magpie-ultra',generator_reported_by_publisher='Llama-3.1-405B-Instruct',shards=used,tokenizer='Qwen2.5-Coder-0.5B-Instruct',tokenizer_sha256=sha(at),template='original-style Llama 3 headers; exact retained text; tokenized using documented Qwen dictionary; role segment tokenization',train_docs=rows,valid_selected_holdouts=hold,duplicate_removed=dups,filtered=filtered,generated_content_tokens=actual,template_inclusive_tokens=raw,raw_templated_sha256=raw_digest.hexdigest(),binary_bytes=out.stat().st_size,partition_input_sha256=sha(out))
 atomic(out.with_suffix('.json'),manifest)
 print('TOKEN_PREPARATION_COMMITTED',json.dumps(manifest,sort_keys=True),flush=True)
if __name__=='__main__':main()
