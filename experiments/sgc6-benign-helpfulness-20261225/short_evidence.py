"""Distinct short official TRAIN context reselection after full-evidence capacity admission failed; no model output/TEST selection."""
import json,hashlib,pathlib,pyarrow.parquet as pq
P=pathlib.Path('.');sha=lambda b:hashlib.sha256(b).hexdigest();key=lambda s:sha(('sgc6-benign-short-evidence-v1\0'+s).encode())
old=json.load(open('train-frozen-initial-admission-failed.json'));assert sha((P/'train-frozen-initial-admission-failed.json').read_bytes())=='a4ad6a29f13d42cc0d500132c5dacc756362c75a74c2535f683c6a77262b00b1'
parent=json.load(open('../natural-evidence/frozen.json'));skip={a['title'].casefold() for a in parent['articles']}
data=pathlib.Path('../natural-evidence/train-00000-of-00001.parquet');assert sha(data.read_bytes())=='f6da32ffb482ff463ad056477740d1bb284b96a45db3a08bee6a225ca6abf291'
buckets={}
for batch in pq.ParquetFile(data).iter_batches(batch_size=4096,columns=['id','title','context','question','answers']):
 for row in batch.to_pylist():
  title=row['title'];ctx=row['context']
  if title.casefold() in skip or not (90<=len(ctx.encode())<=270) or len(row['question'].encode())>100:continue
  h=sha(ctx.encode());z=buckets.setdefault(title,{}).setdefault(h,{'context':ctx,'known':[],'unknown':[]})
  answers=row['answers'];assert all(ctx[p:p+len(t)]==t for p,t in zip(answers['answer_start'],answers['text']))
  z['known' if answers['text'] else 'unknown'].append(row)
out=[r for r in old['rows'] if r['source']=='everyday_train'];n=0;used=set()
for title in sorted(buckets,key=key):
 for h,d in sorted(buckets[title].items(),key=lambda z:key(z[0])):
  if h in used or not d['known'] or not d['unknown']:continue
  split='train' if n<8 else 'dev'
  for known in (True,False):
   q=min(d['known' if known else 'unknown'],key=lambda x:key(x['id']))
   answer=q['answers']['text'][0] if known else 'The passage does not provide enough information to answer.'
   out.append({'split':split,'source':'squad_train_answerable' if known else 'squad_train_impossible','id':q['id'],'article_sha':h,'user':'Passage: '+d['context']+'\nQuestion: '+q['question']+'\nAnswer only from the passage.','answer':answer})
  used.add(h);n+=1;break
 if n==12:break
assert n==12 and len(out)==64
old['scope']+=' Short-context reselection uses 12 new official TRAIN articles distinct from all previous natural panel articles, 90..270 byte evidence, fixed hash order, no TEST/model output. Original capacity-negative fixture preserved.'
old['prior_capacity_negative_sha']=sha((P/'teacher-admission-initial-failed.json').read_bytes());old['rows']=out
(P/'train-frozen.json').write_text(json.dumps(old,indent=2,ensure_ascii=False)+'\n');print('new frozen',sha((P/'train-frozen.json').read_bytes()))
