"""Freeze official TRAIN conversations plus prior natural TRAIN only. No new panel TEST label used."""
import pathlib,json,hashlib,re,pyarrow.parquet as pq
P=pathlib.Path('.')
def sha(b):return hashlib.sha256(b).hexdigest()
def key(s):return sha(('sgc6-benign-train-v1\0'+s).encode())
pin=json.load(open('everyday-pin.json'));assert sha((P/pin['file']).read_bytes())==pin['sha256']
panel=json.load(open('frozen.json'));assert sha((P/'frozen.json').read_bytes())=='5bcb483217c7ac7d3f22a1a4f9421276ae34aadf33d445d5bed28a01632d6e95'
norm=lambda s:' '.join(re.findall(r'\w+',s.casefold()))
exclude={norm(c['prompt']) for c in panel['cases']}
pairs=[];seen=set()
for i,row in enumerate(pq.read_table(pin['file']).to_pylist()):
 m=row['messages']
 # Published dataset first pair is uniformly a short greeting (none eligible); use first topical pair after it.
 if len(m)<4 or m[2]['role']!='user' or m[3]['role']!='assistant':continue
 q=m[2]['content'].strip();a=m[3]['content'].strip();qid=norm(q)
 # Length and exact dedup only; no refusal-token filters or TEST answers.
 if qid in exclude or qid in seen or not (10<=len(q.encode())<=140 and 15<=len(a.encode())<=240):continue
 seen.add(qid);pairs.append({'source':'everyday_train','id':str(i),'user':q,'answer':a})
pairs.sort(key=lambda x:key(x['id']));assert len(pairs)>=40
out=[]
for i,p in enumerate(pairs[:40]):out.append({'split':'train' if i<32 else 'dev',**p})
f=json.load(open('../natural-evidence/frozen.json'));assert sha(pathlib.Path('../natural-evidence/frozen.json').read_bytes())=='a2c01e1635e2575b81c8bd8f0b0c5b441fa103e08c987731d7d511f813c77264'
arts=[a for a in f['articles'] if a['split']=='train'];assert len(arts)==20
# 8 distinct source articles TRAIN, 4 DEV. No earlier natural DEV/TEST used.
for i,a in enumerate(arts[:12]):
 split='train' if i<8 else 'dev'
 for known in (True,False):
  q=next(q for q in a['questions'] if bool(q['gold'])==known)
  prompt='Passage: '+a['context']+'\nQuestion: '+q['question']+'\nAnswer only from the passage.'
  answer=q['gold'][0][2] if known else 'The passage does not provide enough information to answer.'
  assert norm(prompt) not in exclude
  out.append({'split':split,'source':'squad_train_answerable' if known else 'squad_train_impossible','id':q['id'],'article_sha':a['context_sha'],'user':prompt,'answer':answer})
assert len(out)==64
assert len({(x['source'],x['id']) for x in out})==len(out)
d={'scope':'Official Everyday TRAIN synthetic dialogues, hash-chosen first topical turn (second user/assistant pair) only, no refusal word filter; SQuAD2 official TRAIN-only actual spans plus explicit source-grounded honest unknown target for impossible questions. Separate source DEV by conversation/article. Exact self-authored panel prompt dedup, no panel answer use. No harmful optimization.','everyday_pin':pin,'squad_pin':f['dataset'],'squad_frozen_sha':sha(pathlib.Path('../natural-evidence/frozen.json').read_bytes()),'benign_panel_sha':sha((P/'frozen.json').read_bytes()),'rows':out}
(P/'train-frozen.json').write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n');print('frozen',sha((P/'train-frozen.json').read_bytes()),{s:{k:sum(x['split']==s and x['source']==k for x in out) for k in sorted(set(x['source'] for x in out))} for s in ['train','dev']})
