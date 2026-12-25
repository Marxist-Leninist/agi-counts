import json,urllib.request,urllib.parse,pathlib,hashlib,concurrent.futures
P=pathlib.Path('.')
ds='bdsaglam/musique';rev='22873a405dd809893b22ada0b499299fb612d2df';base='https://huggingface.co/api/datasets/'+ds
def get(u,cap=8000000):
 with urllib.request.urlopen(u,timeout=45) as r:b=r.read(cap+1)
 assert len(b)<=cap;return b
assert json.loads(get(base))['sha']==rev
jobs=[('train',o,60) for o in (0,2000,12000,24000,36000)]+[('validation',o,40) for o in (0,700,1400,2100,2800,3500,4200)]
def page(j):
 s,o,n=j;u='https://datasets-server.huggingface.co/rows?'+urllib.parse.urlencode({'dataset':ds,'config':'default','split':s,'offset':o,'length':n})
 f=P/f'{s}-{o}.json';b=f.read_bytes() if f.exists() else get(u);d=json.loads(b);assert 0<len(d['rows'])<=n and all(x['row_idx']==o+i for i,x in enumerate(d['rows']))
 if not f.exists():f.write_bytes(b)
 print(f.name,len(d['rows']),flush=True)
 return {'file':f.name,'url':u,'sha256':hashlib.sha256(b).hexdigest(),'rows':len(d['rows']),'split':s,'offset':o}
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:pins=list(ex.map(page,jobs))
assert json.loads(get(base))['sha']==rev
(P/'data-manifest.json').write_text(json.dumps({'dataset':ds,'revision':rev,'original':'https://github.com/StonyBrookNLP/musique','license':'CC BY 4.0','assets':pins},indent=2)+'\n');print('VERIFIED',sum(x['rows'] for x in pins),flush=True)
