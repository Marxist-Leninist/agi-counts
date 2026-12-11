"""Exact CNTFLAT1 scoring from indexed zstd via a compact memory-mapped index."""
import argparse, array, collections, functools, json, math, mmap, os, struct, sys, threading
from pathlib import Path
import zstandard
HDR=struct.Struct('<8s4Q2d9QQ')
IDX=struct.Struct('<QQ12I')
SIDE=struct.Struct('<II8sQ')
class ExactCounts:
 def __init__(self,path,expect):
  self.fd=os.open(path,os.O_RDONLY | getattr(os,"O_BINARY",0)); self.mm=None; self.read_lock=threading.Lock()
  try:self._bind(expect)
  except BaseException:self.close();raise
 def _bind(self,expect):
  size=os.fstat(self.fd).st_size
  m,n,name,self.ix=SIDE.unpack(self.pread(24,size-24))
  if (m,n,name)!=(0x184d2a50,16,b'CNTLOC01') or not 512<=self.ix<size-24:raise ValueError('invalid CNTLOC01')
  m,n,name,self.num=SIDE.unpack(self.pread(24,self.ix))
  if (m,name)!=(0x184d2a50,b'CNTIDX01') or n!=16+64*self.num or self.ix+8+n!=size-24:
   raise ValueError('invalid CNTIDX01')
  self.z=zstandard.ZstdDecompressor();self.h=HDR.unpack(self.z.decompress(self.pread(512,0),max_output_size=136,allow_extra_data=True))
  if self.h[:5]!=(b'CNTFLAT1',expect,expect,201000,8) or not self.num:raise ValueError('not the requested exact checkpoint shape')
  # No O(number_of_blocks) Python tuples; only map the tiny footer/index slice.
  alignment=self.ix//mmap.ALLOCATIONGRANULARITY*mmap.ALLOCATIONGRANULARITY
  self.offset=self.ix-alignment+24
  self.mm=mmap.mmap(self.fd,size-alignment,offset=alignment,access=mmap.ACCESS_READ)
  self.bounds=[self.left(0,self.num,(order,),0) for order in range(10)]
  if self.bounds[0]!=0 or self.bounds[-1]!=self.num:raise ValueError('index order range')
  self.uni=array.array('I',[0])*self.h[3]
  for i in range(self.bounds[0],self.bounds[1]):
   b=self.block(i)
   for j in range(0,len(b),2):
    token,c=b[j:j+2]
    if token>=self.h[3] or not c or self.uni[token]:raise ValueError('invalid unigram index')
    self.uni[token]=c
  if sum(self.uni)!=expect:raise ValueError('unigram total mismatch')
 def left(self,lo,hi,key,k):
  while lo<hi:
   mid=(lo+hi)//2; row=self.index(mid)
   item=(row[4],) if k==0 else row[5:5+k]
   if item<key:lo=mid+1
   else:hi=mid
  return lo
 def index(self,i):return IDX.unpack_from(self.mm,self.offset+64*i)
 @functools.lru_cache(maxsize=512)
 def block(self,i):
  off,word,nb,nw,k,*_=self.index(i)
  if not (0<nb<=32768 and 0<nw<=4096 and 512<=off and off+nb<=self.ix):raise ValueError('invalid compressed block')
  raw=self.z.decompress(self.pread(nb,off),max_output_size=nw*4)
  if len(raw)!=4*nw or nw%(k+2):raise ValueError('invalid block width')
  return memoryview(raw).cast('I')
 def group(self,k,key,answer):
  lo,hi=self.bounds[k:k+2]; idx=max(lo,self.left(lo,hi,key,k)-1)
  c=n=0
  while idx<hi and self.index(idx)[5:5+k]<=key:
   b=self.block(idx);stride=k+2
   a,z=0,len(b)//stride
   while a<z:
    m=(a+z)//2;off=m*stride
    if tuple(b[off:off+k])<key:a=m+1
    else:z=m
   for j in range(a*stride,len(b),stride):
    if tuple(b[j:j+k])!=key:break
    n+=b[j+k+1]
    if b[j+k]==answer:c+=b[j+k+1]
   idx+=1
  return c,n
 def score(self,ctx,token,decoder):
  _,n,p,v,depth,alpha,mix,*_=self.h
  if token>=v or any(t>=v for t in ctx):raise ValueError('token out of vocabulary')
  prior=(self.uni[token]+alpha)/(n+alpha*v)
  groups=[]
  for k in range(min(8,len(ctx)),0,-1):
   c,N=self.group(k,tuple(ctx[-k:][::-1]),token)
   if N:
    if decoder=='fast':return (1-mix)*c/N+mix*prior
    groups.append((c,N))
  if decoder=='fast':return prior
  tau={'cascade96':96.,'cascade128':128.}[decoder]
  for c,N in reversed(groups):prior=(c+tau*prior)/(N+tau)
  return prior
 def pread(self,n,off):
  if hasattr(os,"pread"): return os.pread(self.fd,n,off)
  with self.read_lock:
   os.lseek(self.fd,off,os.SEEK_SET)
   chunks=[]; left=n
   while left:
    b=os.read(self.fd,left)
    if not b:break
    chunks.append(b); left-=len(b)
   return b"".join(chunks)
 def close(self):
  self.block.cache_clear()
  if self.mm is not None:self.mm.close()
  os.close(self.fd)
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('model',type=Path);ap.add_argument('split',type=Path);ap.add_argument('output',type=Path)
 ap.add_argument('--decoder',choices=['fast','cascade96','cascade128'],default='fast')
 ap.add_argument('--expect',type=int,default=3_200_000_000)
 x=ap.parse_args(); assert sys.byteorder=='little'
 docs=json.loads((x.split/'documents.json').read_text())
 by={d['document_sha256']:d for d in docs};assert len(by)==len(docs)
 tokens=array.array('I');tokens.frombytes((x.split/'tokens.u32').read_bytes())
 m=ExactCounts(x.model,x.expect)
 try:
  with (x.split/'positions.jsonl').open() as f,x.output.open('x') as o:
   previous=-1
   for line in f:
    p=json.loads(line);i=p['token_index']; d=by[p['document_sha256']]
    if not previous<i or not d['token_start']<=i<d['token_start']+d['token_length'] or p['target']!=tokens[i]:
     raise ValueError('position/target/document mismatch')
    previous=i
    p['p_short']=m.score(tokens[max(i-8,d['token_start']):i],tokens[i],x.decoder)
    if not math.isfinite(p['p_short']) or not 0<p['p_short']<=1:raise ValueError('bad short probability')
    o.write(json.dumps(p)+'\n')
 finally:m.close()
if __name__=='__main__':main()
