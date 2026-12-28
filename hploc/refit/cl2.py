from cl import *
from collections import Counter
for s in ('dragon.raw','sponza.raw','conference.bin','sibenik.bin','rnd'):
    N=load('data/dn_%s.txt'%s); T=Counter(); L=Counter(); ex=[]
    for c in N:
        t=c['t']; left=[h for h,e in t.items() if e[4]==1 and e[0]>1 and dep(h)<5]; lost=min(12-c['k'],len(left)) if c['k']<12 else 0
        o4=sum(1 for h in c['open'] if dep(h)==4); prof=tuple(sum(1 for h in c['open'] if dep(h)==d) for d in range(5))
        cnt5=sum(1 for h,e in t.items() if e[4]<2 and dep(h)==5)
        if c['k']<12: T[('children<12, openable left' if left else 'children<12, nothing left')]+=1
        else: T['12 children']+=1
        if lost: L[(prof,'depth5 kids',cnt5,'lost',lost)]+=1; ex.append(c)
    print(s,dict(T)); 
    for k,v in L.most_common(12): print('   ',k,v)
