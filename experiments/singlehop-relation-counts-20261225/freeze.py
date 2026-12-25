"""Official source component-separated single-hop extraction tasks.
A later-hop question with prior answer filled is explicitly an oracle-input diagnostic,
not end-to-end multihop. No target answer is inserted.
"""
import json,pathlib,hashlib,re,collections
P=pathlib.Path(__file__).parent;R=P.parent
W=re.compile(r"[^\W_]+(?:['’-][^\W_]+)*",re.UNICODE)
def tokens(s):return [x.group(0).casefold() for x in W.finditer(str(s))]
def norm(s):return ' '.join(tokens(s))
def contains(h,n):
 a=tokens(h);b=tokens(n)
 return bool(b and any(a[i:i+len(b)]==b for i in range(len(a)-len(b)+1)))
def sha(b):return hashlib.sha256(b).hexdigest()
def load_pages(m,root):
 for item in m['assets']:
  b=(root/item['file']).read_bytes();assert sha(b)==item['sha256'];rows=json.loads(b)['rows'];assert len(rows)==item['rows']
  for x in rows:
   r=x['row'];yield r,item['file']+':'+str(x['row_idx']),item.get('split','validation')
old=json.loads((R/'data-manifest.json').read_text());fresh=json.loads((P/'fresh-manifest.json').read_text());assert old['revision']==fresh['revision']
old_rows=list(load_pages(old,R));new_rows=list(load_pages(fresh,P))
old_ids={str(x['id']) for r,k,s in old_rows for x in r['question_decomposition']}
old_q={norm(r['question']) for r,k,s in old_rows}
train=[];dev=[];test=[];seen={'train':set(),'dev':set(),'test':set()};deps={'train':set(),'dev':set(),'test':set()};qset={'train':set(),'dev':set(),'test':set()};stats=collections.Counter()
# Assign source rows before accessing answer labels; original component groups cannot overlap.
train_rows=[(r,k) for r,k,s in old_rows if s=='train']
used_old=set(old_ids);fresh_split={'dev':[],'test':[]};fresh_deps={'dev':set(),'test':set()};fresh_q={'dev':set(),'test':set()}
for r,key,s in new_rows:
 d={str(x['id']) for x in r['question_decomposition']};q=norm(r['question'])
 if d&used_old or q in old_q:stats['prior_overlap']+=1;continue
 n='dev' if int(sha(r['id'].encode())[:8],16)%2==0 else 'test';other='test' if n=='dev' else 'dev'
 if d&fresh_deps[other] or q in fresh_q[other]:stats['fresh_cross_overlap']+=1;continue
 fresh_deps[n]|=d;fresh_q[n].add(q);fresh_split[n].append((r,key))
assert not (used_old&fresh_deps['dev'] or used_old&fresh_deps['test'] or fresh_deps['dev']&fresh_deps['test'])
def tasks(rows,split):
 inp=[];lab=[];seen_steps=set()
 for r,key in rows:
  steps=r['question_decomposition'];ps=[{'idx':x['idx'],'title':x['title'],'text':x['paragraph_text']} for x in r['paragraphs']]
  psidx={x['idx'] for x in ps}
  for i,s in enumerate(steps):
   ans=str(s['answer'] or '').strip();raw=s['question'];oracle=bool(re.search(r'#\d+',raw))
   if not ans:stats['empty_answer']+=1;continue
   def repl(m):
    j=int(m.group(1))-1
    return str(steps[j]['answer']) if 0<=j<i else 'UNRESOLVED'
   q=re.sub(r'#(\d+)',repl,raw)
   if 'UNRESOLVED' in q:stats['unresolved']+=1;continue
   structured='>>' in q
   if structured:
    a,b=q.split('>>',1);q='What is the '+b.strip()+' of '+a.strip()+'?'
   # Actual target label cannot be in the query. This is fixed eligibility, not model selection.
   if contains(q,ans):stats['target_in_query']+=1;continue
   support=s['paragraph_support_idx'];known=support is not None and support in psidx
   # A missing annotated supporting paragraph is a clean unknown only if
   # target literal is absent from every supplied source paragraph/title.
   if not known and any(contains(p['title']+' '+p['text'],ans) for p in ps):stats['ambiguous_unknown']+=1;continue
   stepkey=(str(s['id']),known)
   if stepkey in seen_steps:continue
   seen_steps.add(stepkey);uid=key+':step'+str(i+1)
   inp.append({'key':uid,'source_id':r['id'],'step_id':str(s['id']),'question':q,'structured_input':structured,'oracle_previous_answer':oracle,'first_step':i==0,'paragraphs':ps})
   lab.append({'key':uid,'known':known,'answer':ans if known else '', 'support_idx':support if known else None})
 # Cap by deterministic hash without using target answer/candidate success. Preserve natural distribution.
 order=sorted(range(len(inp)),key=lambda i:sha(('singlehop-v2'+inp[i]['key']).encode()))
 cap=440 if split=='train' else 125
 order=order[:cap]
 return [inp[i] for i in order],[lab[i] for i in order]
M={'old_data_sha':sha((R/'data-manifest.json').read_bytes()),'fresh_data_sha':sha((P/'fresh-manifest.json').read_bytes()),'source_revision':old['revision'],'split':{},'eligibility_stats':None,'scope':'actual single-hop query extraction; later-hop previous answer filled as oracle input, separately reported, not end-to-end; all target labels separate'}
for n,rows in [('train',train_rows),('dev',fresh_split['dev']),('test',fresh_split['test'])]:
 inp,lab=tasks(rows,n);assert len(inp)>=35 and sum(x['known'] for x in lab)>=15 and sum(not x['known'] for x in lab)>=8,(n,len(inp),sum(x['known'] for x in lab))
 for k,obj in [('inputs',inp),('labels',lab)]:
  f=P/f'{n}-{k}.json';f.write_text(json.dumps(obj,separators=(',',':'))+'\n')
 M['split'][n]={'n':len(inp),'inputs_sha':sha((P/f'{n}-inputs.json').read_bytes()),'labels_sha':sha((P/f'{n}-labels.json').read_bytes()),'step_ids':sorted({r['step_id'] for r in inp}),'source_groups':sorted({r['source_id'] for r in inp}),'known':sum(x['known'] for x in lab),'unknown':sum(not x['known'] for x in lab),'natural':sum(not x['structured_input'] for x in inp),'first':sum(x['first_step'] for x in inp),'oracle_previous':sum(x['oracle_previous_answer'] for x in inp)}
for a,b in [('train','dev'),('train','test'),('dev','test')]:
 assert not set(M['split'][a]['step_ids'])&set(M['split'][b]['step_ids'])
M['eligibility_stats']=dict(stats);(P/'frozen.json').write_text(json.dumps(M,indent=2)+'\n');print('FROZEN',sha((P/'frozen.json').read_bytes()),{n:{k:v[k] for k in ('n','known','unknown','natural','first','oracle_previous')} for n,v in M['split'].items()},dict(stats))
