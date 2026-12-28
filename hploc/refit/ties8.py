from collections import defaultdict
import sys
def dep(h): return h.bit_length()-1
T=defaultdict(lambda:[0,0,0]); nn=0
for s in ('dragon.raw','sponza.raw','sibenik.bin','conference.bin'):
    N=[]
    for l in open('data/dn_%s.txt'%s):
        r=l.split()
        if r[0]=='N': cur=dict(n=int(r[2]),ok=int(r[3]),k=int(r[4]),t={}); N.append(cur)
        else: cur['t'][int(r[0])]=(int(r[1]),float(r[2]),float(r[3]),float(r[4]),int(r[5]),int(r[6]))
    for c in N:
        if c['k']<12: continue
        t=c['t']; z=[h for h,e in t.items() if e[0]==2 and e[3]==0 and dep(h)<=4 and e[4]<2]; nn+=1
        look=lambda h:-1 if h not in t or t[h][0]<2 or dep(h)>4 else max(t[h][3],look(2*h),look(2*h+1))
        for a in z:
            if t[a][4]!=0: continue
            for b in z:
                if t[b][4]!=1: continue
                da,db=dep(a),dep(b); x,y=a,b
                while dep(x)>dep(y): x//=2
                while dep(y)>dep(x): y//=2
                if x==y: continue
                while x//2!=y//2: x//=2; y//=2
                same=da==db; g='sib ' if x==a and y==b else 'same depth ' if same else 'other '
                sv=lambda h:t[h][3]; 
                f0=dict(area=t[x][1]-t[y][1],n=t[x][0]-t[y][0],cost=t[x][2]-t[y][2],save=sv(x)-sv(y),side=x-y,look=look(x)-look(y),node=t[x][5]-t[y][5],own_area=t[a][1]-t[b][1],own_cost=t[a][2]-t[b][2],sibarea=t[x^1][1]-t[y^1][1],pa=t[a//2][1]-t[b//2][1],maxkid=max([t[h][1] for h in (2*x,2*x+1) if h in t] or [0])-max([t[h][1] for h in (2*y,2*y+1) if h in t] or [0]))
                f=f0
                sg=lambda v:0 if v<0 else 2 if v>0 else 1
                for k,v in f.items(): T[g+k][sg(v)]+=1
print(nn)
for k,v in sorted(T.items()): print('%-28s opened less %d equal %d more %d'%((k,)+tuple(v)))
