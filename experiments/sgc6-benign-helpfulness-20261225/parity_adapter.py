"""Reference FP32 adapter arithmetic from exact native teacher hidden vectors; no refit."""
import json,hashlib,pathlib,numpy as np
P=pathlib.Path('.');r=json.load(open('adapter-receipt.json'));assert r['selected_scale']>0
b=(P/'adapter-private.f32').read_bytes();assert hashlib.sha256(b).hexdigest()==r['private_weights_sha']
d=np.frombuffer(b,dtype='<f4');proj=d[:288*32].reshape(288,32);mu=d[288*32:288*32+32];std=d[288*32+32:288*32+64];W=d[288*32+64:].reshape(33,4096)
m=json.load(open('teacher-receipt.json'))['manifest'];rows=[]
for x in m[:8]+m[-8:]:
 h=np.fromfile(x['files']['h']['file'],dtype='<f4').reshape(-1,288)[0]
 q=np.clip((h/max(np.linalg.norm(h),1e-9)@proj-mu)/std,-4,4)
 feat=np.r_[q,np.float32(1.)];delta=r['selected_scale']*2*np.tanh((feat@W)/2)
 rows.append({'i':x['i'],'hidden_file':x['files']['h']['file'],'hidden_sha':x['files']['h']['sha256'],'delta':delta.tolist()})
(P/'adapter-parity-local.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
print('reference',len(rows),hashlib.sha256((P/'adapter-parity-local.json').read_bytes()).hexdigest())
