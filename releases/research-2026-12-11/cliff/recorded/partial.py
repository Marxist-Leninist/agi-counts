"""Hold distance fixed and vary the number of distinct short lookup keys."""
from one_shot import Overlay,Plus,vendor,data,sha
from history_counts import HistoryCounts
from pathlib import Path
import json,math
def run():
    known=[(x['observed'][:3],x['target']) for x in json.load(open('native.json'))['rows'] if x['kind']=='replay']
    r=Overlay(data,vendor/'causal6200',cache_entries=550000);r.native_order=r.order
    out=[]
    try:
        # Insert a single group marker token, followed by seven constant tokens.
        end=r.enc.encode_ordinary(', give me the exact code:')
        markers=[r.enc.encode_ordinary(' '+chr(ord('A')+j)) for j in range(26)]
        for w in 'red blue white black green pink silver orange yellow grey bluebird tree day week year house car lake rock wood sound time moon star daybook wind evening morning light ocean river city town cloud music summer water fire team first text letter word cup space school work map small big far name room cat dog apple'.split():
            tok=r.enc.encode_ordinary(' '+w)
            if len(tok)==1 and tok not in markers:markers.append(tok)
        assert len(markers)>=64 and len(end)==7 and all(len(t)==1 for t in markers)
        for n in (1,2,4,8,16,32,64):
            pairs=[(key+markers[i%n]+end,y) for i,(key,y) in enumerate(known)]
            assert all(r.enc.encode_ordinary(r.enc.decode(q))==q for q,y in pairs)
            r.bind(pairs)
            h=HistoryCounts().fit(pairs)
            c=dict(keys=len({tuple(q[-8:]) for q,y in pairs}),weighted=0,upgraded=0,active=0,weighted_bits=0.,upgraded_bits=0.,history_bytes=len(h.dumps()))
            assert c['keys']==n
            for q,y in pairs:
                w=r.feature(q);c['active']+=int(bool(w))
                for name,weights in [('weighted',w),('upgraded',h.augment(q,w))]:
                    pred=r.pick(q,weights,y,64)
                    c[name]+=int(pred['correct']);c[name+'_bits']-=math.log2(pred['p'])/64
            print(c,flush=True);out.append(c)
        Path('partial.json').write_text(json.dumps(dict(results=out,source_sha256=sha(Path(__file__).read_bytes())),indent=2))
    finally:r.proc.terminate();r.proc.wait(timeout=5);r.m.close()
if __name__=='__main__':run()
