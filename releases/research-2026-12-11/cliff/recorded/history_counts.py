"""Count complete contexts, sharing prefixes. Expose an optional sparse vote to Plus.
No task labels, text patterns, or tokenizer-specific constants. Default mode is exact.
"""
from collections import Counter
import json,zlib
class HistoryCounts:
    def __init__(self,cap=4096):
        self.cap=cap
        self.rows={}
        self.prefix=()
        self.suffix=()
        self.branch={}
    def fit(self,pairs):
        self.rows={};self.branch={};self.prefix=();self.suffix=()
        for context,y in pairs:
            if not (1<=len(context)<=self.cap):raise ValueError('outside context budget')
            self.rows.setdefault(tuple(context),Counter())[int(y)]+=1
        if len(self.rows)<4:return self
        lo=min(self.rows);hi=max(self.rows)
        n=0
        while n<min(len(lo),len(hi)) and lo[n]==hi[n]:n+=1
        tail=0
        for xs in zip(*(reversed(q) for q in self.rows)):
            if len(set(xs))!=1:break
            tail+=1
        # Infer one separating token from the set of histories, if possible.
        # All other tokens are shared. Unknown, conflicting and repeated keys stay unresolved.
        if n and n+1+tail==len(lo) and all(len(x)==len(lo) for x in self.rows):
            self.prefix=lo[:n];self.suffix=lo[n+1:]
            self.branch={x[n]:c for x,c in self.rows.items()}
            self.rows.clear()
        return self
    def vote(self,context,mode='strict'):
        if mode not in ('strict','gap','off'):raise ValueError(mode)
        if mode=='off' or len(context)>self.cap:return None
        q=tuple(context)
        if self.branch:
            n=len(self.prefix)
            if q[:n]!=self.prefix or len(q)<=n:return None
            c=self.branch.get(q[n])
            if not c:return None
            if q[n+1:]!=self.suffix:
                if mode!='gap' or len(self.suffix)<2 or len(q)<n+3:return None
                if q[-2:]!=self.suffix[-2:]:return None
                if any(t in self.branch for t in q[n+1:]):return None
        else:c=self.rows.get(q)
        if not c or len(c)!=1:return None
        return next(iter(c))
    def augment(self,context,existing,mode='strict'):
        token=self.vote(context,mode)
        if token is None:return existing
        # Add one unit of evidence to a normalized short-context prior. The native
        # model still combines its original history and long-distance weights.
        result=dict(existing);result[token]=result.get(token,0.)+1.
        return result
    def dumps(self):
        enc=lambda c:sorted(c.items())
        obj=[1,self.cap,self.prefix,self.suffix,[(k,enc(v)) for k,v in sorted(self.branch.items())],[(k,enc(v)) for k,v in sorted(self.rows.items())]]
        return zlib.compress(json.dumps(obj,separators=(',',':')).encode(),6)
    @classmethod
    def loads(cls,b):
        v,cap,p,s,branch,rows=json.loads(zlib.decompress(b))
        if v!=1:raise ValueError('version')
        o=cls(cap);o.prefix=tuple(p);o.suffix=tuple(s)
        o.branch={k:Counter(dict(c)) for k,c in branch};o.rows={tuple(k):Counter(dict(c)) for k,c in rows}
        return o
