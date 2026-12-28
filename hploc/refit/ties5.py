from collections import defaultdict
import numpy as np, math
f32=np.float32
def un(p,q): return [min(p[k],q[k]) if k%2==0 else max(p[k],q[k]) for k in range(6)]
def area(b):
    x,y,z=b[1]-b[0],b[3]-b[2],b[5]-b[4]; return x*y+y*z+z*x
def grid(p,q):
    s=0
    for k in range(3):
        a=(p[2*k]+p[2*k+1])/2; b=(q[2*k]+q[2*k+1])/2; A=int(a*256);B=int(b*256);d=A^B
        if not d: continue
        h=2.0**(d.bit_length()-1-8); t=lambda v:abs(v-h*math.floor(v/h+.5)); s+=2*h*min(t(a),t(b))
    return s
T=defaultdict(lambda:[0,0]); n=[0,0]
for l in open('data/ties.txt'):
    r=l.split(' R ')[0].split(); ok,up,dn=map(int,r[:3])
    if min(up,dn): continue
    n[ok]+=1; U=[[float(v) for v in r[11+7*k:17+7*k]] for k in range(3)]; W=[[float(v) for v in r[31+6*k:37+6*k]] for k in range(4)]; sc=W[3]
    mid=[float(f32(.5)*(f32(sc[2*k])+f32(sc[2*k+1]))) for k in range(3)]; z=max(sc[2*k+1]-sc[2*k] for k in range(3)); S=16777216/z
    E=[[((w[j]-mid[j//2])*S+8388608) for j in range(6)] for w in W[:3]]
    A=lambda B:(area(un(B[0],B[1])),area(un(B[0],B[2]))); G=lambda B:(grid(B[0],B[1]),grid(B[0],B[2]))
    ae,ge=A(E),G(E); au,gu=A(U),G(U); sg=lambda v:(v>1e-3)-(v<-1e-3)
    ot=[(math.log2(max(1e-9,abs(x)))) for x in (1,)]
    for k,v in dict(areaExact=sg(ae[0]-ae[1]),gridExact=sg(ge[0]-ge[1]),bothExact=sg(sum((ae[0],ge[0]))-ae[1]-ge[1]),areaE_gridU=sg(ae[0]+gu[0]-ae[1]-gu[1]),areaU_gridE=sg(au[0]+ge[0]-au[1]-ge[1])).items(): T[(k,v)][ok]+=1
print(n)
for k,v in sorted(T.items()): print(k,'wrong %d right %d'%tuple(v))
