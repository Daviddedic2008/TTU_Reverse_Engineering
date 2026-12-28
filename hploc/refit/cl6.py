from cl import *
from cl3 import sim
from collections import Counter
A=[];B=[]
for s in ('dragon.raw','sponza.raw','conference.bin'):
    for c in load('data/dn_%s.txt'%s):
        t=c['t']
        if c['n']>60: continue
        op=[h for h in c['open'] if h>1]; left=[h for h,e in t.items() if e[4]==1 and e[0]>1 and dep(h)<5]
        lo=min(t[h][3] for h in op); d5=[h for h,e in t.items() if e[4]==1 and e[0]>1 and dep(h)==5 and e[3]>lo+1e-9]
        if not d5: continue
        lost=min(12-c['k'],len(left))
        (A if lost else B).append((c,lost,len(d5)))
print('with a level 5 node ranked above the last opened one: lost',len(A),'not lost',len(B))
print('number of such level 5 nodes: lost',Counter(x[2] for x in A),'not lost',Counter(x[2] for x in B))
prof=lambda c:tuple(sum(1 for h in c['open'] if dep(h)==d) for d in range(5))
print('open per level, lost',Counter(prof(x[0]) for x in A).most_common(8)); print('open per level, not lost',Counter(prof(x[0]) for x in B).most_common(12))
def show(c,lost):
    t=c['t']; it=[(e[3],h) for h,e in t.items() if e[0]>1 and h>1 and dep(h)<=5 and e[4]<2]; it.sort(reverse=True)
    print(' n',c['n'],'k',c['k'],'lost',lost,' '.join('%s%s%.2f'%(bin(h)[3:],'+' if t[h][4]==0 else '*' if dep(h)==5 else '-',100*s/t[1][1]) for s,h in it))
print('LOST'); [show(c,l) for c,l,_ in A[:12]]
P=(1,1,2,3,3),(1,1,2,4,2),(1,2,2,2,3),(1,2,2,3,2)
print('NOT LOST, 1 at level 1'); [show(c,l) for c,l,_ in [x for x in B if prof(x[0])[:3] in ((1,1,2),(1,2,2))][:16]]
