from cl import *
from collections import Counter
for s in ('dragon.raw','sponza.raw','rnd'):
    N=load('data/dn_%s.txt'%s); D=Counter()
    for c in N: D[(max(dep(h) for h,e in c['t'].items() if e[4]==1),c['k'])]+=1
    print(s,sorted(D.items()))
N=load('data/dn_dragon.raw.txt'); shown=Counter()
for c in N:
    t=c['t']
    if min(t[2][0],t[3][0])!=1 or c['n']>18 : continue
    a=c['ok'],c['k']<12
    if shown[a]>=3: continue
    shown[a]+=1; tot=t[1][1]
    print('--- n',c['n'],'children',c['k'],'old rule',['wrong','right'][c['ok']])
    for h,e in sorted(t.items(),key=lambda x:-x[1][3]):
        if e[0]>1 and h>1: print('   %-8s depth %d n %d save %.4f %s'%(bin(h)[3:],dep(h),e[0],100*e[3]/tot,['OPENED','closed','(below)'][e[4]]))
