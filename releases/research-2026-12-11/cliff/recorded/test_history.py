from history_counts import HistoryCounts
pairs=[([2,4,i]+[1]*11,100+i) for i in range(20,90)]
for seq in [pairs,pairs[:2],pairs+[([4,5,6],3)],pairs[::-1]]:
 h=HistoryCounts().fit(seq);g=HistoryCounts.loads(h.dumps())
 for x,y in seq:
  assert h.vote(x)==g.vote(x)==y
  assert g.vote(x,'off')==None and g.vote(x+[99])==None
  assert g.augment(x,{y:5})=={y:6}
assert g.vote([2,4,21,9,8,7,1,1],'gap')==121
assert g.vote([2,4,21,9,8,7,1,1])==None
assert g.vote([2,4,21,22,1,1],'gap')==None
assert g.vote([2,4,999]+[1]*11)==None
h=HistoryCounts().fit(pairs+[(pairs[0][0],999)])
assert h.vote(pairs[0][0])==None
h=HistoryCounts().fit([(q,900-y) for q,y in pairs])
assert all(h.vote(q)==900-y for q,y in pairs)
print('Verified strict and gapped lookup, disabled, unknown, collisions, changed answers, serialisation and full-context fallback.')
