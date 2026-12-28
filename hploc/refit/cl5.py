from cl import *
from cl3 import sim
from collections import Counter
N=[c for c in load('data/dn_big.txt') if c['n']>200]; print(len(N),'nodes >200')
F=[]
for c in N:
    m=sim(c,99,False)
    if m!=c['open']: F.append((c,m))
print('failed',len(F),Counter((len(m-c['open']),len(c['open']-m),c['k']) for c,m in F).most_common(6))
W=Counter(); tot=0
for c,m in F:
    w=c['open']-m; l=m-c['open']
    if len(w)!=1 or len(l)!=1: continue
    w=next(iter(w)); l=next(iter(l)); t=c['t']; tot+=1
    fr=[h for h,e in t.items() if e[4]==1 and e[0]>1 and dep(h)<=4]+[w]
    s=lambda h:t[h][3] if h in t and t[h][0]>1 else -1e9
    def lk(h,d): return -1e9 if h not in t or t[h][0]<2 or dep(h)>d else max(s(h),lk(2*h,d),lk(2*h+1,d))
    def S(h,d): return 0 if h not in t or t[h][0]<2 or dep(h)>d else s(h)+max(0,S(2*h,d))+max(0,S(2*h+1,d))
    def P(h,d): return 0 if h not in t or t[h][0]<2 or dep(h)>d else s(h)+max(0,P(2*h,d),P(2*h+1,d))
    f={'own':s,'look4':lambda h:lk(h,4),'look5':lambda h:lk(h,5),'look6':lambda h:lk(h,6),'S4':lambda h:S(h,4),'S5':lambda h:S(h,5),'P4':lambda h:P(h,4),'P5':lambda h:P(h,5),'area':lambda h:t[h][1],'cost':lambda h:t[h][2],'n':lambda h:t[h][0],'d4 kids only':lambda h:max(s(2*h),s(2*h+1)) if dep(h)==3 else -1e9}
    for k,g in f.items():
        W[k,'best of all']+=all(g(w)>=g(h) for h in fr); W[k,'beats loser']+=g(w)>g(l); W[k,'rank%d'%min(5,sum(g(h)>g(w) for h in fr))]+=1
    W['depth w,l',dep(w),dep(l)]+=1; W['w bits',bin(w)[3:]]+=1; W['l bits',bin(l)[3:]]+=1
print('single swaps',tot)
for k in ('own','look4','look5','look6','S4','S5','P4','P5','area','cost','n','d4 kids only'): print(k,'best of all',W[k,'best of all'],'beats loser',W[k,'beats loser'],[W[k,'rank%d'%i] for i in range(6)])
print({k:v for k,v in W.items() if 'bits' in k[0] or 'depth' in k[0]})
