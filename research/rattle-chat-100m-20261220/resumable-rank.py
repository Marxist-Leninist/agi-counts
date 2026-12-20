"""Durable orchestration only; compacting, frequencies, tie order and rank are native Rattle."""
import concurrent.futures as cf, contextlib, fcntl, hashlib, json, os, re, shutil, struct, subprocess as s, tempfile
from pathlib import Path
os.chdir(Path(__file__).resolve().parent); os.umask(0o077)
root=Path('production'); source=root/'buckets'; native=Path('merge/resumable').resolve(); final=root/'100m.ckpt'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(x,label):
 if not x:raise RuntimeError(label)
def jwrite(p,x):
 stage=p.with_suffix('.tmp')
 with stage.open('w') as f:
  json.dump(x,f,sort_keys=True); f.flush();os.fsync(f.fileno())
 os.replace(stage,p)
def ident(p):
 st=p.stat();return [st.st_ino,st.st_size,st.st_mtime_ns]
m=json.loads((source/'manifest.json').read_bytes()); sizes=m['bucket_counts']; total=sum(sizes)
check(m['body_tokens']>=150_000_000 and len(sizes)==256 and total==sum(m['tag_counts']),'wrong source ledger')
directory=root/('compact-'+sha(source/'manifest.json')[:12]+'-'+sha(native)[:12]);directory.mkdir(exist_ok=True)
reserve=3<<30; result_size=1200000028
with (directory/'lock').open('a') as lk:
 fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
 def process(n):
  name=f'part-{n}.u64le'; original=source/name; p=directory/name; j=directory/f'part-{n}.json'
  identity=ident(original);check(identity[1]==8*sizes[n],f'raw length {n}')
  if p.is_file() and j.is_file():
   rec=json.loads(j.read_bytes())
   check(rec['input']==identity and p.stat().st_size==rec['rows']*12 and sha(p)==rec['compact_sha256'],f'corrupt durable bucket {n}')
   return rec['rows']
  with tempfile.TemporaryDirectory(dir=directory,prefix=f'part{n}.') as tmp:
   out=Path(tmp)/'encoded'
   r=s.run([native,'compact',original,out],capture_output=True,text=True,check=True)
   h=re.search(r'COMPACT rows=(\d+) events=(\d+)',r.stdout)
   check(h is not None and int(h[2])==sizes[n] and out.stat().st_size==12*int(h[1]) and ident(original)==identity,f'bad compaction receipt {n}')
   rec={'input':identity,'compact_sha256':sha(out),'rows':int(h[1])}
   os.replace(out,p);jwrite(j,rec)
   return rec['rows']
 count=0
 with cf.ThreadPoolExecutor(max_workers=4) as workers:
  for begin in range(0,256,4):
   if final.exists() and (root/'checkpoint.json').exists():
    print('Original native run already committed verified output.');raise SystemExit(0)
   todo=list(range(begin,begin+4))
   worst=12*sum(sizes[n] for n in todo if not (directory/f'part-{n}.json').exists())
   # The older process may also be about to write its one result.
   check(shutil.disk_usage(root).free>=reserve+result_size+worst,'workspace reserve')
   count+=sum(workers.map(process,todo))
   if begin%16==12:print('DURABLE_COUNTS',begin+4,count,flush=True)
 check(count>=100_000_000,f'only {count} distinct entries, no padding')
 with Path('full-run.lock').open('a') as original_lock:
  fcntl.flock(original_lock,fcntl.LOCK_EX)
  if final.exists() and (root/'checkpoint.json').exists():
   print('Original native run already committed verified output.');raise SystemExit(0)
  check(not final.exists(),'unexpected unreceipted checkpoint')
  check(shutil.disk_usage(root).free>=reserve+result_size,'workspace reserve before rank')
  with tempfile.TemporaryDirectory(dir=directory,prefix='final.') as tmp:
   out=Path(tmp)/'checkpoint'
   s.run([native,'rank',directory,'100000000',out],check=True)
   with out.open('rb') as f:
    check(f.read(8)==b'SGCT100M','bad checkpoint header')
    n,ev,minimum=struct.unpack('<QQI',f.read(20))
    check(n==100_000_000 and ev==total and minimum>=1 and out.stat().st_size==result_size,'bad checkpoint counters')
    for i in (0,1,n//4,n//2,3*n//4,n-2,n-1):
     f.seek(28+12*i); k,v=struct.unpack('<QI',f.read(12))
     check(k<(1<<56) and v>=minimum,'bad sampled entry')
   rec={'status':'ready','entries':n,'all_updates':ev,'min_count':minimum,'bytes':out.stat().st_size,'sha256':sha(out),'distinct_candidates':count,'counting_engine':'native Rattle resumable'}
   os.replace(out,final);jwrite(root/'checkpoint.json',rec)
   print('EXACT_100M_CHECKPOINT_COMMITTED',json.dumps(rec),flush=True)
