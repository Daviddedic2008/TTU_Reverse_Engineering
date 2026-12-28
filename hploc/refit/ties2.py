from collections import defaultdict
import math
S=defaultdict(lambda:[0,0]); P=defaultdict(lambda:[0,0]); X=defaultdict(lambda:[0,0])
def top(v): return v
for l in open('data/ties.txt'):
    r=l.split(); ok,up,dn,s=map(int,r[:4])
    if min(up,dn): continue
    S[s][ok]+=1
    b=[float(x) for x in r[11:17]]
    c=tuple((b[2*k]+b[2*k+1])/2/16777216 for k in range(3))
    P[(s,)+tuple(round(x*200) for x in c)][ok]+=1
    for k in range(3): X[(k,'%.3f'%(math.floor(c[k]*8)/8))][ok]+=1
    X[('half',tuple(x>=.5 for x in c))][ok]+=1
    X[('maxbin',max(math.floor(-math.log2(x)) for x in c))][ok]+=1
print('scenes',sorted(S.items()))
m=[v for v in P.values() if sum(v)>=3]; print('clusters with 3+ ties:',m)
for k,v in sorted(X.items(),key=str): print(k,v)
