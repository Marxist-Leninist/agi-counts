import json,urllib.request,urllib.parse,pathlib,hashlib,concurrent.futures
P=pathlib.Path('.');ds='bdsaglam/musique';rev='22873a405dd809893b22ada0b499299fb612d2df';base='https://huggingface.co/api/datasets/'+ds
def get(u,cap=5000000):
 with urllib.request.urlopen(u,timeout=45) as r:b=r.read(cap+1)
 assert len(b)<=cap;return b
assert json.loads(get(base))['sha']==rev
offsets=(100,450,800,1150,1500,1850,2200,2550,2900,3250,3600,3950,4300,4650)
# None overlap prior validation API slices at 0,700,1400,2100,2800,3500,4200 length40.
assert all(not (set(range(o,o+25))&set(range(p,p+40))) for o in offsets for p in (0,700,1400,2100,2800,3500,4200))
def page(o):
 u='https://datasets-server.huggingface.co/rows?'+urllib.parse.urlencode({'dataset':ds,'config':'default','split':'validation','offset':o,'length':25})
 f=P/f'validation-{o}.json';b=f.read_bytes() if f.exists() else get(u);d=json.loads(b);assert len(d['rows'])==25 and all(x['row_idx']==o+i for i,x in enumerate(d['rows']))
 if not f.exists():f.write_bytes(b)
 print(f.name,len(d['rows']),flush=True)
 return {'file':f.name,'url':u,'sha256':hashlib.sha256(b).hexdigest(),'rows':25,'offset':o}
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:pins=list(ex.map(page,offsets))
assert json.loads(get(base))['sha']==rev
(P/'fresh-manifest.json').write_text(json.dumps({'dataset':ds,'revision':rev,'original':'https://github.com/StonyBrookNLP/musique','license':'CC BY 4.0','assets':pins},indent=2)+'\n');print('VERIFIED',sum(x['rows'] for x in pins))
