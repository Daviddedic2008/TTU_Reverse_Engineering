from cl import *
from cl3 import sim
import sys
fn,mx,skip=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 0
N=load('data/dn_%s.txt'%fn); F=[c for c in N if sim(c,99,False)!=c['open'] and c['k']==12]
print(len(F))
F.sort(key=lambda c:len(sim(c,99,False)-c['open']))
for c in F[skip:skip+mx]:
    m=sim(c,99,False); t=c['t']; tot=t[1][1]
    p=lambda h:bin(h)[3:]
    print('--- n',c['n'],'wrongly opened',[p(h) for h in m-c['open']],'should open',[p(h) for h in c['open']-m])
    for h,e in sorted(t.items(),key=lambda x:-x[1][3]):
        if e[0]>1 and h>1 and dep(h)<=5: print('   %-7s d%d n %-3d area %8.4f cost %8.4f save %.5f %s'%(p(h),dep(h),e[0],100*e[1]/tot,100*e[2]/tot,100*e[3]/tot,'open ' if h in c['open'] else '', ) + (' <- model opens' if h in m and h not in c['open'] else ' <- OptiX opens' if h in c['open'] and h not in m else ''))
