import os,sys,time,random,json,math,re,collections as C,unicodedata as u
from pathlib import Path
import numpy as np
from sacrebleu.metrics import BLEU,CHRF
import sentencepiece as sp
import pyarrow.parquet as pq
N=24000
R=777
def norm(s): return ' '.join(u.normalize('NFKC',s).casefold().split())
def read(f):
 return [(x['en'],x['de']) for batch in pq.ParquetFile(f+'.parquet').iter_batches(batch_size=8192,columns=['translation']) for x in batch.column(0).to_pylist()]
test=read('test')
dev=read('validation')
if not Path('data.json').exists():
 blocked={norm(x) for x,y in test+dev}
 p=pq.ParquetFile('train.parquet')
 print('first train shard',p.metadata.num_rows, 'row groups',p.num_row_groups,'test',len(test),'dev',len(dev),flush=True)
 # Exact random row sample across all row groups in the first parquet shard, up to 20% spare for filtering.
 choose=sorted(random.Random(R).sample(range(p.metadata.num_rows),N+N//5)); import bisect
 out=[]; j=0; seen=set()
 for i in range(p.num_row_groups):
  end=j+p.metadata.row_group(i).num_rows
  take=choose[bisect.bisect_left(choose,j):bisect.bisect_left(choose,end)]
  if take:
   t=p.read_row_group(i,columns=['translation']).take([k-j for k in take]).column(0).to_pylist()
   for e in t:
    x,y=e['en'],e['de']; h=norm(x)
    if h not in blocked and h not in seen and 5<=len(x.split())<=42 and 5<=len(y.split())<=46:
     out.append((x,y)); seen.add(h)
  j=end
 random.Random(R).shuffle(out); out=out[:N]
 Path('data.json').write_text(json.dumps(out,ensure_ascii=False))
 Path('sp.txt').write_text('\n'.join(s.replace('\n',' ') for pair in out for s in pair)+'\n')
 sp.SentencePieceTrainer.train(input='sp.txt',model_prefix='sp',vocab_size=2000,model_type='bpe',character_coverage=1.,pad_id=0,unk_id=1,bos_id=2,eos_id=3,num_threads=2)
train=json.loads(Path('data.json').read_text())
tok=sp.SentencePieceProcessor(model_file='sp.model')
V=tok.get_piece_size(); EOS=3; BOS=2
def enc(text): return tok.encode(text,out_type=int)
def dec(ids): return tok.decode([k for k in ids if k>3 or k==1])
A=[(enc(x)[:64],enc(y)[:64]) for x,y in train]
X=[enc(x)[:160] for x,y in test]
print('eligible',len(A),'source tokens',sum(len(x) for x,y in A),'target tokens',sum(len(y) for x,y in A),flush=True)
def score(tag,gs):
 refs=[[y for x,y in test]]; bleu=BLEU(); chrf=CHRF()
 v=dict(model=tag,n=len(gs),BLEU=bleu.corpus_score(gs,refs).score,chrF=chrf.corpus_score(gs,refs).score,bleu_sig=str(bleu.get_signature()),chrf_sig=str(chrf.get_signature()))
 Path(tag+'.pred.json').write_text(json.dumps(gs,ensure_ascii=False))
 print(json.dumps(v),flush=True)
 return v
def counts():
 start=time.perf_counter()
 # Native autoregressive Counts: target histories and positional source windows each cast weighted count votes.
 # Local lexical votes are learned by hard position alignment, not by table lookup of entire translations.
 gram=collections=[C.defaultdict(C.Counter) for _ in range(4)]
 loc=C.defaultdict(C.Counter); ratios=[]; gram[0][()].update([EOS]); ix=C.defaultdict(list); freq=C.Counter()
 for i,(x,y) in enumerate(A):
  hist=[BOS]
  for j,t in enumerate(y+[EOS]):
   for k in range(4):
    if k<=len(hist): gram[k][tuple(hist[-k:]) if k else ()][t]+=1
   if j<len(y) and x:
    position=(j+.5)*len(x)/max(1,len(y))-.5
    p=min(len(x)-1,max(0,round(position)))
    for q in range(max(0,p-1),min(len(x),p+2)):
     loc[x[q]][t]+= 3 if p==q else 1
   hist.append(t)
  if x: ratios.append(len(y)/len(x))
  pairs=set(zip(x,x[1:]))
  for b in pairs: ix[b].append(i)
  freq.update(pairs)
 med=float(np.median(ratios))
 top={k:[(a,n/sum(c.values())) for a,n in c.most_common(12)] for k,c in loc.items()}
 GG=[{h:[(w,n/sum(c.values())) for w,n in c.most_common(12)] for h,c in g.items()} for g in gram]
 print('COUNTS TRAIN',time.perf_counter()-start,'entries',sum(sum(len(c) for c in g.values()) for g in gram)+sum(len(c) for c in loc.values()),'len ratio',med,flush=True)
 def generate(x):
  if not x: return ''
  target=max(1,min(100,int(round(len(x)*med))))
  out=[BOS]
  for j in range(target):
   p=min(len(x)-1,int((j+.5)*len(x)/target)); votes=C.defaultdict(float)
   for q in range(max(0,p-1),min(len(x),p+2)):
    for t,w in top.get(x[q],[]): votes[t]+=w*(1 if q==p else .22)
   for k in range(1,4):
    if k<=len(out):
     for t,w in GG[k].get(tuple(out[-k:]),[]): votes[t]+=(.11,.17,.23)[k-1]*w
   if EOS in votes: del votes[EOS]
   if not votes: break
   if len(out)>2 and out[-1]==out[-2]: votes[out[-1]]*=0.4
   out.append(max(votes,key=votes.get))
  return dec(out)
 def nearest(x):
  vals=C.Counter()
  for b in set(zip(x,x[1:])):
   pool=ix[b]
   if len(pool)>400: continue
   w=math.log((len(A)+1)/(1+freq[b]))
   for i in pool: vals[i]+=w
  if not vals: return ''
  idx=max(vals,key=lambda i: vals[i]/math.sqrt(max(1,len(A[i][0]))))
  return train[idx][1]
 for tag,fn in [('counts-native',generate),('nearest-copy',nearest)]:
  st=time.perf_counter(); gs=[fn(x) for x in X]; score(tag,gs); print(tag,'eval seconds',time.perf_counter()-st,flush=True)
 score('source-copy',[x for x,y in test])
def transformer():
 import torch
 import torch.nn as nn
 from torch.nn import functional as F
 torch.manual_seed(R); torch.set_num_threads(2); torch.set_num_interop_threads(1)
 dim=64
 class MT(nn.Module):
  def __init__(self):
   super().__init__(); self.emb=nn.Embedding(V,dim,padding_idx=0)
   self.tr=nn.Transformer(d_model=dim,nhead=4,num_encoder_layers=2,num_decoder_layers=2,dim_feedforward=128,batch_first=True,dropout=0.1)
   self.proj=nn.Linear(dim,V,bias=False); self.proj.weight=self.emb.weight
   vals=torch.arange(192).unsqueeze(1)*torch.exp(torch.arange(0,dim,2)*(-math.log(10000)/dim))
   pe=torch.zeros(192,dim); pe[:,0::2]=torch.sin(vals); pe[:,1::2]=torch.cos(vals); self.register_buffer('pe',pe)
  def embp(self,x): return self.emb(x)*math.sqrt(dim)+self.pe[:x.shape[1]]
  def encode(self,x):
   pad=x.eq(0); return self.tr.encoder(self.embp(x),src_key_padding_mask=pad),pad
  def decode(self,mem,pad,y):
   z=self.tr.decoder(self.embp(y),mem,tgt_mask=torch.ones((y.shape[1],y.shape[1]),dtype=torch.bool).triu(1),tgt_key_padding_mask=y.eq(0),memory_key_padding_mask=pad,tgt_is_causal=True)
   return z
  def forward(self,x,y):
   mem,pad=self.encode(x); return self.proj(self.decode(mem,pad,y))
 def ppad(seq):
  return nn.utils.rnn.pad_sequence([torch.tensor(x,dtype=torch.long) for x in seq],batch_first=True)
 model=MT()
 with torch.no_grad():
  nn.init.normal_(model.emb.weight,std=(dim**-.5))
  model.emb.weight[0].zero_()
 print('Correction fixed before this run: tied table stdev d_model^-0.5, inverse square root LR after 100-step linear warm-up from train-loss diagnosis.',flush=True)
 dev_ids=random.Random(R).sample(range(len(dev)),96)
 dev_a=[(enc(dev[i][0])[:64],enc(dev[i][1])[:64]) for i in dev_ids]
 def dev_loss():
  model.eval()
  val=0.; z=0
  with torch.inference_mode():
   for i in range(0,len(dev_a),24):
    seq=dev_a[i:i+24]
    x=ppad([s+[EOS] for s,t in seq]); y=ppad([[BOS]+t+[EOS] for s,t in seq])
    v=model(x,y[:,:-1])
    val+=float(F.cross_entropy(v.reshape(-1,V),y[:,1:].reshape(-1),ignore_index=0,reduction='sum'))
    z+=int(y[:,1:].ne(0).sum())
  model.train()
  return val/z
 print('DEV 0',dev_loss(),flush=True)
 print('TRANSFORMER params',sum(p.numel() for p in model.parameters()),flush=True)
 opt=torch.optim.AdamW(model.parameters(),lr=.001,betas=(.9,.98),eps=1e-9)
 rng=random.Random(R); t0=time.perf_counter(); n=0; tokens=0; total=0.
 size=48
 batches=[]
 for i in range(1):
  ids=list(range(len(A))); rng.shuffle(ids); pool=[]
  for j in range(0,len(ids),size*20):
   b=sorted(ids[j:j+size*20],key=lambda idx:max(map(len,A[idx])))
   pool += [b[k:k+size] for k in range(0,len(b),size)]
  rng.shuffle(pool); batches+=pool
 for idxs in batches:
  n+=1
  for group in opt.param_groups: group['lr']=.002*min(n/100,(100/n)**.5)
  seq=[A[i] for i in idxs]
  x=ppad([s+[EOS] for s,t in seq]); y=ppad([[BOS]+t+[EOS] for s,t in seq])
  v=model(x,y[:,:-1]); loss=F.cross_entropy(v.reshape(-1,V),y[:,1:].reshape(-1),ignore_index=0,label_smoothing=.1)
  opt.zero_grad();loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
  total+=float(loss.detach()); tokens+=sum(len(s)+len(t)+2 for s,t in seq)
  if n in [50,100] or n%100==0 or n==len(batches):
   print('STEP',n,'loss',total/(50 if n<=100 else 100),'tokens',tokens,'seconds',time.perf_counter()-t0,flush=True)
   total=0.
  if n in [100,500]: print('DEV',n,dev_loss(),flush=True)
  if n==len(batches):
   torch.save(model.state_dict(),'calibrated500.tmp');os.replace('calibrated500.tmp','calibrated500.pt')
 print('TRANSFORMER TRAINED',n,tokens,time.perf_counter()-t0,flush=True)
if sys.argv[1]=='counts': counts()
if sys.argv[1]=='transformer': transformer()
