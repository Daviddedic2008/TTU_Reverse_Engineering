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
                same=dep(a)==dep(b); g=('same depth ' if same else 'any ')
                sg=lambda v:0 if v<0 else 2 if v>0 else 1
                f=dict(area=t[a][1]-t[b][1],parentarea=t[a//2][1]-t[b//2][1],parentsave=t[a//2][3]-t[b//2][3],parentcost=t[a//2][2]-t[b//2][2],parentn=t[a//2][0]-t[b//2][0],heap=a-b,node=t[a][5]-t[b][5],pnode=t[a//2][5]-t[b//2][5],side=(a&1)-(b&1),revheap=int(bin(a)[3:][::-1] or '0',2)-int(bin(b)[3:][::-1] or '0',2),parentlook=look(a//2)-look(b//2),sib=t[a^1][1]-t[b^1][1],gparentsave=(t[a//4][3] if a>=4 else 9)-(t[b//4][3] if b>=4 else 9))
                for k,v in f.items(): T[g+k][sg(v)]+=1
print(nn)
for k,v in sorted(T.items()): print('%-28s opened less %d equal %d more %d'%((k,)+tuple(v)))
