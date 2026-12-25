"""Freeze source-ID separated train, tuning and untouched local test. No answer-based split."""
import hashlib,json,pathlib
P=pathlib.Path(__file__).parent
def sha(b):return hashlib.sha256(b).hexdigest()
m=json.loads((P/'data-manifest.json').read_text());rows=[]
for p in m['assets']:
 b=(P/p['file']).read_bytes();assert sha(b)==p['sha256']
 d=json.loads(b)['rows'];assert len(d)==p['rows']
 for x in d:
  r=x['row'];r['_source_key']=p['file']+':'+str(x['row_idx']);r['_split_source']=p['split'];rows.append(r)
def qnorm(s):return ' '.join(s.lower().split())
train=[];dev=[];test=[];usedq=set();usedid=set();train_dep=set();dev_dep=set();test_dep=set();source_group={}
for r in rows:
 if r['_split_source']!='train':continue
 deps={str(x['id']) for x in r['question_decomposition']};q=qnorm(r['question']);id=r['id']
 # Keep original answerable/unanswerable pairs as distinct instances, use all source groups in one split.
 key=(id,r['answerable'])
 if key in usedid:continue
 usedid.add(key);train_dep|=deps;usedq.add(q);train.append(r)
for r in rows:
 if r['_split_source']!='validation':continue
 deps={str(x['id']) for x in r['question_decomposition']};q=qnorm(r['question']);id=r['id'];key=(id,r['answerable'])
 if deps&train_dep or q in usedq or key in usedid:continue
 # All rows with the same source id go together. Reject cross-split component overlap.
 s='dev' if int(sha(id.encode())[:8],16)%2==0 else 'test'
 prior=source_group.get(id)
 if prior is not None and prior!=s:continue
 if (s=='dev' and deps&test_dep) or (s=='test' and deps&dev_dep):continue
 if s=='dev':dev.append(r);dev_dep|=deps
 else:test.append(r);test_dep|=deps
 source_group[id]=s;usedid.add(key)
assert not (train_dep&dev_dep or train_dep&test_dep or dev_dep&test_dep)
assert not ({qnorm(x['question']) for x in train}&{qnorm(x['question']) for x in dev+test})
assert not ({qnorm(x['question']) for x in dev}&{qnorm(x['question']) for x in test})
manifest={'source_sha':sha((P/'data-manifest.json').read_bytes()),'split':{},'note':'Train/validation original official split; local DEV/TEST deterministic ID partition, exclude any shared decomposition component; labels not used for selection except distinct answerability twins.'}
for n,rs in [('train',train),('dev',dev),('test',test)]:
 assert len(rs)>=30
 # Input data and ground truth are deliberately stored separately.
 inp=[];gt=[]
 for r in rs:
  inp.append({'key':r['_source_key'],'id':r['id'],'question':r['question'],'paragraphs':[{'idx':x['idx'],'title':x['title'],'paragraph_text':x['paragraph_text']} for x in r['paragraphs']]})
  gt.append({'key':r['_source_key'],'answerable':r['answerable'],'answer':r['answer'],'aliases':r['answer_aliases'],'support':[x['idx'] for x in r['paragraphs'] if x['is_supporting']],'hops':len(r['question_decomposition'])})
 for suffix,obj in [('inputs',inp),('labels',gt)]:
  f=P/f'{n}-{suffix}.json';f.write_text(json.dumps(obj,separators=(',',':'))+'\n')
 manifest['split'][n]={'n':len(rs),'inputs_sha':sha((P/f'{n}-inputs.json').read_bytes()),'labels_sha':sha((P/f'{n}-labels.json').read_bytes()),'row_keys':[r['_source_key'] for r in rs],'component_count':len({'id:'+str(x['id']) for r in rs for x in r['question_decomposition']})}
(P/'frozen.json').write_text(json.dumps(manifest,indent=2)+'\n');print('FROZEN',sha((P/'frozen.json').read_bytes()),{n:x['n'] for n,x in manifest['split'].items()})
