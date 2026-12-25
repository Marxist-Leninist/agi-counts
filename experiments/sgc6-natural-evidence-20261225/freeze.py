"""Freeze by article title; sample official training and validation without looking at model outputs."""
import json,hashlib,pathlib,re,pyarrow.parquet as pq
P=pathlib.Path('.')
def sha(b):return hashlib.sha256(b).hexdigest()
def key(s):return sha(('sgc6-squad-natural-v1\x00'+s).encode())
pins=json.loads((P/'data-pins.json').read_text())
for a in pins['assets']:
 b=(P/a['file']).read_bytes();assert sha(b)==a['sha256'] and len(b)==a['bytes']
def collect(file):
 buckets={}
 for batch in pq.ParquetFile(file).iter_batches(batch_size=4096,columns=['id','title','context','question','answers']):
  for row in batch.to_pylist():
   ctx=row['context']; title=row['title']
   # Length admission independent of answers; fit native model window conservatively.
   if not (220<=len(ctx.encode('utf8'))<=700 and 2<=len(ctx.split('.'))):continue
   k=sha(ctx.encode());b=buckets.setdefault(title,{})
   if k not in b:b[k]={'context':ctx,'known':[],'unknown':[]}
   a=row['answers']; ans=[]
   for st,txt in zip(a['answer_start'],a['text']):
    assert ctx[st:st+len(txt)]==txt
    ans.append([len(ctx[:st].encode()),len(ctx[:st+len(txt)].encode()),txt])
   if not row['question'].strip():continue
   rr={'id':row['id'],'question':row['question'],'gold':ans}
   b[k]['known' if ans else 'unknown'].append(rr)
 return buckets
def pick(buckets,n,split,skip_titles=set(),skip_contexts=set()):
 out=[]
 for title in sorted(buckets,key=key):
  if title.casefold() in skip_titles:continue
  found=None
  for h,d in sorted(buckets[title].items(),key=lambda x:key(x[0])):
   if h in skip_contexts or len(d['known'])<2 or len(d['unknown'])<2:continue
   found=(h,d);break
  if found is None:continue
  h,d=found; out.append({'split':split,'title':title,'context_sha':h,'context':d['context'],'questions':sorted(d['known'],key=lambda x:key(x['id']))[:2]+sorted(d['unknown'],key=lambda x:key(x['id']))[:2]})
  skip_titles.add(title.casefold());skip_contexts.add(h)
  if len(out)==n:break
 assert len(out)==n,(split,len(out))
 return out
train=collect('train-00000-of-00001.parquet');valid=collect('validation-00000-of-00001.parquet')
titles=set();contexts=set()
out=pick(train,20,'train',titles,contexts)+pick(valid,8,'dev',titles,contexts)+pick(valid,8,'test',titles,contexts)
assert len(titles)==len(contexts)==36 and len({q['id'] for p in out for q in p['questions']})==144
# Counterfactuals derived ONLY from actual TEST unanswerable rows: use equal-length semantic decoy questions
# from another article (not training). Exact no-match certified only if no gold strings occur, not semantics.
f={'schema':'sgc6-squad-natural-article-disjoint-v1','scope':'Small balanced subset: 20 official train articles; 8+8 official validation articles DEV/TEST, one context/article, two answerable/two unanswerable each. Selected by fixed hash; no model outcomes. All gold spans exact verified UTF8 bytes. Not official full benchmark.','dataset':pins,'articles':out}
(P/'frozen.json').write_text(json.dumps(f,ensure_ascii=False,indent=2)+'\n')
print('frozen',sha((P/'frozen.json').read_bytes()),'36 articles, 144 questions')
print('length bytes total',sum(len(x['context'].encode()) for x in out))
