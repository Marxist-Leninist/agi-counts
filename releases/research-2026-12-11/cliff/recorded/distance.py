"""Exact replays only. Compare a one-count overlay with amplified and two suffix memorisers.
Every template gets its own empty overlay and the same 64 random associations.
A distinct key is moved outside the eight-token suffix by progressively adding common tokens.
"""
from one_shot import Overlay,Plus,source,sha,vendor,data
from pathlib import Path
from collections import Counter,defaultdict
import json,time,math,zstandard as zs,struct
def run():
    rows=json.load(open('native.json'))['rows']
    known=[(x['observed'],x['target']) for x in rows if x['kind']=='replay']
    r=Overlay(data,vendor/'causal6200',cache_entries=550000)
    r.native_order=r.order
    suffixes=['','.',', code:',', tell me the code:',', give me the exact code:',', give me the exact stored code:',', give me the exact stored code now:',', please give me the exact stored code now:']
    results=[]
    try:
        for tail in suffixes:
            sec=time.perf_counter()
            ends=r.enc.encode_ordinary(tail)
            # Feed token IDs to maintain a one-token response even for adjacent numbers.
            records=[(ctx[:3]+ends,y) for ctx,y in known]
            assert all(ctx==r.enc.encode_ordinary(r.enc.decode(ctx)) for ctx,_ in records)
            r.bind(records)
            res=dict(tail=tail,tokens_after_id=len(ends),unique_endings=len({tuple(q[-8:]) for q,_ in records}))
            for k in (1,8):
                cnt=defaultdict(Counter)
                for q,y in records:cnt[tuple(q[-k:])][y]+=1
                res['suffix'+str(k)]=sum(max(row.values()) for row in cnt.values())
            # Number of stored context-token entries and the exact bytes needed by this delta encoding.
            delta=b''.join(struct.pack('<B'+'I'*(len(key)+2),len(key),*key,t,c) for key,row in sorted(r.delta.items()) for t,c in sorted(row.items()))
            res['entries']=sum(len(row) for row in r.delta.values())
            res['zstd_suffix_bytes']=len(zs.ZstdCompressor(level=6).compress(delta))
            res.update(base=0,once=0,weighted=0,active=0)
            gold={k:[] for k in ('base','once','weighted')}
            for q,y in records:
                w=r.feature(q);res['active']+=bool(w)
                for mode,n in [('base',0),('once',1),('weighted',64)]:
                    ans=r.pick(q,w,y,n);res[mode]+=ans['correct'];gold[mode].append(ans['p'])
            for mode in gold:res[mode+'_bits']=-sum(math.log2(p) for p in gold[mode])/len(records)
            res['seconds']=time.perf_counter()-sec
            print(res,flush=True);results.append(res)
        assert any(r['tokens_after_id']==8 for r in results)
        Path('distance.json').write_text(json.dumps(results,indent=2))
    finally:r.proc.terminate();r.proc.wait(timeout=5);r.m.close()
if __name__=='__main__':run()
