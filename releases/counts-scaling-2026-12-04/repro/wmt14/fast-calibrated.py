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
 model=MT(); print('TRANSFORMER params',sum(p.numel() for p in model.parameters()),flush=True)
 import sys
 path=sys.argv[2]
 assert path in ['early250.pt','step500.pt','model.pt','calibrated500.pt']
 model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
 model.eval()
 def shape(v): return v.reshape(v.shape[0],v.shape[1],4,16).transpose(1,2)
 def inverse(v): return v.transpose(1,2).reshape(v.shape[0],v.shape[2],64)
 def lin(x,a,k):
  return F.linear(x,a.in_proj_weight[k*64:(k+1)*64],a.in_proj_bias[k*64:(k+1)*64])
 def cache(mem):
  return [(shape(lin(mem,l.multihead_attn,1)),shape(lin(mem,l.multihead_attn,2))) for l in model.tr.decoder.layers]
 def tick(y,step,m,p,c,kv):
  h=model.emb(y)*math.sqrt(dim)+model.pe[step:step+1]
  for li,l in enumerate(model.tr.decoder.layers):
   a=l.self_attn; q,k,v=map(shape,F.linear(h,a.in_proj_weight,a.in_proj_bias).chunk(3,dim=-1))
   if kv[li] is not None:
    k=torch.cat((kv[li][0],k),dim=-2);v=torch.cat((kv[li][1],v),dim=-2)
   kv[li]=(k,v)
   h=l.norm1(h+a.out_proj(inverse(F.scaled_dot_product_attention(q,k,v))))
   a=l.multihead_attn; q=shape(lin(h,a,0)); k,v=c[li]
   h=l.norm2(h+a.out_proj(inverse(F.scaled_dot_product_attention(q,k,v,(~p)[:,None,None,:]))))
   h=l.norm3(h+l.linear2(l.activation(l.linear1(h))))
  return model.proj(model.tr.decoder.norm(h) if model.tr.decoder.norm else h)[:,-1]
 ev=time.perf_counter(); out=[None]*len(X)
 with torch.inference_mode():
  # Check cached logits and greedy decisions against the same stock PyTorch implementation.
  n=12
  v=ppad([s+[EOS] for s in X[:n]])
  m,p=model.encode(v); y=torch.full((n,1),BOS,dtype=torch.long)
  c=cache(m); kv=[None]*2; worst=0.; fail=0
  for step in range(24):
   z=tick(y[:,-1:],step,m,p,c,kv)
   orig=model.proj(model.decode(m,p,y)[:,-1])
   worst=max(worst,(orig-z).abs().max().item())
   fail+=int((orig[:,3:].argmax(-1)!=z[:,3:].argmax(-1)).sum())
   y=torch.cat((y,(orig[:,3:].argmax(-1)+3)[:,None]),1)
  print('CACHE PARITY',worst,fail,'out of',n*24,'greedy tokens',flush=True)
  assert worst<0.0002 and not fail
  ids=sorted(range(len(X)),key=lambda i:len(X[i]))
  origcaps=[min(140,int(max(map(len,X[z:z+48]))*1.45+12)) for z in range(0,len(X),48)]
  for j in range(0,len(ids),32):
   pids=ids[j:j+32]; seq=[X[i] for i in pids]
   x=ppad([s+[EOS] for s in seq]); m,p=model.encode(x)
   y=torch.full((len(seq),1),BOS,dtype=torch.long); finished=torch.zeros(len(seq),dtype=torch.bool)
   c=cache(m); kv=[None]*2; tokids=[[] for _ in pids]
   caps=torch.tensor([origcaps[i//48] for i in pids])
   for step in range(int(caps.max())):
    logit=tick(y,step,m,p,c,kv); logit[:,:3]=float('-inf'); h=logit.argmax(-1)
    h[finished | (caps<=step)]=EOS; finished |= h.eq(EOS)
    for ls,t in zip(tokids,h.tolist()):
     if t!=EOS: ls.append(t)
    y=h[:,None]
    if finished.all(): break
   for i,toks in zip(pids,tokids):out[i]=dec(toks)
   if (j//32+1)%24==0: print('DECODED',j+len(pids),'elapsed',time.perf_counter()-ev,flush=True)
 print('CACHE DECODE seconds',time.perf_counter()-ev,flush=True)
 score({'early250.pt':'transformer-250cached','step500.pt':'transformer-500steps','model.pt':'transformer-1000cached','calibrated500.pt':'transformer-calibrated500'}[path],out)
if sys.argv[1]=='counts': counts()
if sys.argv[1]=='transformer': transformer()
