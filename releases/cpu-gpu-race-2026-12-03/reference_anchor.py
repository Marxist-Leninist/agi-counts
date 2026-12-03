from collections import Counter
from counts import retrieval_followers as baseline

def anchor(p):
    n=len(p)
    if n<10:return Counter(),0
    needle=p[-9:]
    found=p.find(needle,0,n-1)
    best=8; followers=Counter(); seen=0
    while found>=0:
        end=found+9
        seen+=1
        if seen>48:return baseline(p)
        upper=min(end,32)
        if upper>=best and p[end-max(9,best):end]==p[n-max(9,best):]:
            lo=max(9,best); hi=upper
            while lo<hi:
                m=(lo+hi+1)//2
                if p[end-m:end]==p[n-m:]:lo=m
                else:hi=m-1
            if lo>best: best=lo; followers.clear()
            followers[p[end]]+=1
        found=p.find(needle,found+1,n-1)
    return followers,best if followers else 0
