"""Matched comparison on the real frozen table. Only write synthetic data here."""
import json,math,time,hashlib,random,collections,os
from pathlib import Path
from one_shot import Overlay,Plus,sha,data,vendor
from history_counts import HistoryCounts
def run():
    started=time.perf_counter()
    n=json.load(open('native.json'))
    assert sha(Path('one_shot.py').read_bytes())==n['source_sha256']
    assert sha(Path('edgecases.json').read_bytes())=='53863ad3a7b56326af294f3f730566632e91f26ae4a3a7024833fd33d50cbea8'
    examples=[(x['observed'][:3],x['target']) for x in n['rows'] if x['kind']=='replay']
    r=Overlay(data,vendor/'causal6200',cache_entries=550000);r.native_order=r.order
    out={'distance':[],'heldout':{},'hashes':{f:sha(Path(f).read_bytes()) for f in ('test_on_counts.py','history_counts.py','edgecases.json')}}
    try:
        enc=r.enc.encode_ordinary
        endings=[enc(x['tail']) for x in json.load(open('distance.json'))]
        assert list(map(len,endings))==[0,1,3,6,7,8,9,10]
        rng=random.Random(119965)
        pool=enc(' quietly observe these ordinary objects with many names beside the lake under a tree near town while some visitors look around and listen to birds on a bright morning')
        for gap in (16,32,128,512,2048,4093):
            endings.append(rng.choices(pool,k=gap-2)+enc(' code:'))
        for tail in endings:
            pairs=[(prefix+tail,y) for prefix,y in examples]
            h=HistoryCounts().fit(pairs)
            blob=h.dumps()
            h=HistoryCounts.loads(blob)
            assert all(h.vote(q)==y for q,y in pairs)
            r.bind(pairs)
            total=dict(once=0,weighted=0,strict=0,strict_weighted=0)
            bits=dict.fromkeys(total,0.0)
            active=0
            for j,(q,y) in enumerate(pairs):
                w=r.feature(q);active+=int(bool(w));extra=h.augment(q,w)
                assert h.augment(q,w,'off')==w
                for method,weight,router in [('once',1,w),('weighted',64,w),('strict',1,extra),('strict_weighted',64,extra)]:
                    pred=r.pick(q,router,y,weight)
                    total[method]+=int(pred['correct'])
                    bits[method]-=math.log2(pred['p'])/64
            item=dict(gap=len(tail),correct=total,bits=bits,router_activations=active,compact_index_bytes=len(blob))
            out['distance'].append(item);print(item,flush=True)
            if len(tail)==8:
                Path('history.zlib').write_bytes(blob)
                # Independent fixture, generated before this control was run.
                for num,case in enumerate(json.load(open('edgecases.json'))):
                    kind=case['kind']; labels=out['heldout'].setdefault(kind,dict(strict=[0,0,0],gap=[0,0,0]))
                    for j in range(64):
                        slots={'a':examples[j],'b':examples[(j+17)%64]}
                        ids={k:r.enc.decode(v[0]).split()[-1] for k,v in slots.items()}
                        ids['x']='ZX557'
                        prompt=case['text'].format(**ids)
                        ctx=enc(prompt);target=case['target']
                        y=slots[target][1] if target else None
                        for m in labels:
                            answer=h.vote(ctx,m)
                            labels[m][0]+=1
                            labels[m][1]+=int(answer is not None)
                            labels[m][2]+=int(answer==y)
                # Force conflicts on all existing histories and require a zero-vote fallback.
                bad=HistoryCounts().fit(pairs+[(q,pairs[(j+1)%64][1]) for j,(q,y) in enumerate(pairs)])
                assert all(bad.vote(q) is None for q,y in pairs)
                changed=HistoryCounts().fit([(q,pairs[(j+1)%64][1]) for j,(q,y) in enumerate(pairs)])
                assert all(changed.vote(q)==pairs[(j+1)%64][1] for j,(q,y) in enumerate(pairs))
                out['contradictions_abstained']=64;out['changed_bindings']=64
            Path('patch-progress.json').write_text(json.dumps(out))
        out['elapsed_s']=time.perf_counter()-started
        out['unigram_bpt']=-sum(math.log2(Plus.prior(r,y)) for _,y in examples)/len(examples)
        Path('patch.json').write_text(json.dumps(out,indent=2))
        print('done',out['heldout'],sha(Path('patch.json').read_bytes()),flush=True)
    finally:
        r.proc.terminate();r.proc.wait(timeout=5);r.m.close()
if __name__=='__main__':run()
