from cl import *
def sim(c,cap,D5=True,maxd=5):
    t=c['t']; look={}
    def L(h):   # best saving at or below, down to the last level that takes part
        if h in look: return look[h]
        e=t.get(h)
        if e is None or e[0]<2 or dep(h)>(5 if D5 else 4): r=-9e9
        else: r=max(e[3],L(2*h),L(2*h+1))
        look[h]=r; return r
    op={1}; kids=[2,3]; blocked=set(); it=1
    while len(kids)<12 and it<cap:
        b=None
        for h in kids:
            if h in blocked or L(h)<-8e9: continue
            k=(L(h),-dep(h))
            if b is None or k>b[0]: b=(k,h)
        if b is None: break
        h=b[1]; it+=1
        if dep(h)>=5: blocked.add(h); continue
        i=kids.index(h); kids[i:i+1]=[2*h,2*h+1]; op.add(h)
    return frozenset(op)
if __name__=='__main__':
    for s in ('dragon.raw','sponza.raw','conference.bin','sibenik.bin','rnd'):
        N=[c for c in load('data/dn_%s.txt'%s)]; N=N[:8000]; r=[]
        r.append(('no level 5',sum(sim(c,99,False)!=c['open'] for c in N)))
        for cap in (11,12,13,14,15,16,20,99): r.append((cap,sum(sim(c,cap)!=c['open'] for c in N)))
        print(s,len(N),r,flush=True)
