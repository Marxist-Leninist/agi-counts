"""Opt-in Discount 32 Plus decoder for AGI Counts 6.2B. Uses the original checkpoint."""
import collections,heapq,json,math
from pathlib import Path
import runtime6200 as mod

NAME="discount32plus"

class Plus(mod.Runtime):
    """One process per concurrent inference, as for the stock runtime."""
    def __init__(self,root,learned,profile=None,cache_entries=520000):
        if profile is None:
            profile=json.loads(Path(__file__).with_name('profile.json').read_bytes())['chosen']
        self.factor,self.router,self.history=profile
        assert 0<=self.factor<=32 and 0<self.router<=1 and 0<=self.history<=.1
        self.cache=collections.OrderedDict()
        self.capacity=cache_entries
        self.entries=0
        self.pruned=self.full=0
        super().__init__(root,learned)

    def stage(self,key):
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        row=self.group(len(key),key)
        n=sum(row.values())
        v=len(row)
        # Keep a small frontier with an upper bound on any omitted count.
        if v>128:
            lead=heapq.nlargest(129,row,key=row.get)
            limit=row[lead.pop()]
        else:
            lead=list(row)
            limit=0
        result=(row,n,v,lead,limit)
        if self.capacity and v<=self.capacity:
            self.cache[key]=result
            self.entries+=v
            while self.entries>self.capacity or len(self.cache)>4096:
                self.entries-=self.cache.popitem(last=False)[1][2]
        return result

    def plan(self,ctx,weights):
        rev=tuple(reversed(ctx[-8:]))
        stages=[]
        for k in range(1,len(rev)+1):
            row,n,v,lead,limit=self.stage(rev[:k])
            if not v:continue
            tau=min(2048.,max(1.,self.factor*math.sqrt(v))) if self.factor else 0.
            stages.append((row,n+tau,tau+.75*v,lead,limit))
        scale=self.router
        norm=1+scale*sum(weights.values())
        recent=collections.Counter(ctx[-256:]) if self.history else {}
        b=self.history if recent else 0.
        unit=b/max(1,min(len(ctx),256))
        def prob(j):
            p=self.prior(j)
            for row,den,carry,_,_ in stages:
                p=(max(0.,row.get(j,0)-.75)+carry*p)/den
            return (1-b)*((p+scale*weights.get(j,0.))/norm)+unit*recent.get(j,0)
        def bound(max_prior):
            p=max_prior
            for _,den,carry,_,limit in stages:
                p=(max(0.,limit-.75)+carry*p)/den
            return (1-b)*p/norm
        return prob,bound,stages,recent

    def probability(self,ctx,weights,token):
        return self.plan(ctx,weights)[0](token)

    def top(self,ctx,decoder,weights,ban,penalized,penalty,k=64,verify=False):
        if decoder!=NAME:
            return super().top(ctx,decoder,weights,ban,penalized,penalty,k,verify)
        assert penalty>=1 and k>0
        prob,bound,stages,recent=self.plan(ctx,weights)
        size=min(len(self.order),max(128,2*k))
        pool=set(self.order[:size])
        pool.update(weights)
        pool.update(recent)
        pool.update(penalized)
        for _,_,_,lead,_ in stages: pool.update(lead)
        pool.intersection_update(self.avail)
        pool.difference_update(ban)
        def score(j):
            return (prob(j)/penalty**penalized.get(j,0),-j)
        ranked=heapq.nlargest(k,pool,key=score)
        prior_tail=self.prior(self.order[size]) if size<len(self.order) else 0.
        # If even a hypothetical token at every remaining upper bound loses,
        # the short list is exact. Otherwise evaluate the whole sparse support.
        if len(ranked)<k or score(ranked[-1])[0]<=bound(prior_tail)*(1+1e-12)+1e-18:
            self.full+=1
            all_ids=set(weights)|set(recent)|set(penalized)
            for row,_,_,_,_ in stages: all_ids.update(row)
            all_ids.intersection_update(self.avail)
            all_ids.difference_update(ban)
            taken=0
            for j in self.order:
                if j in all_ids or j in ban: continue
                all_ids.add(j)
                taken+=1
                if taken>=k: break
            ranked=heapq.nlargest(k,all_ids,key=score)
        else:
            self.pruned+=1
        if not ranked: raise RuntimeError('no eligible token')
        if verify:
            assert ranked==heapq.nlargest(k,self.avail-ban,key=score)
            assert math.isclose(math.fsum(map(prob,range(self.v))),1.,abs_tol=1e-10)
        return [(j,score(j)[0],prob(j)) for j in ranked]

    def reply(self,options,emit=lambda event:None,cancel=None):
        q=mod.parse(dict(options,decoder="discount32"))
        q["decoder"]=NAME
        return self.generate(q,emit,cancel)
