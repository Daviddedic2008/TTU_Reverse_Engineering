from collections import defaultdict
import numpy as np, math
f32=np.float32
T=defaultdict(lambda:[0,0]); n=[0,0]
sg=lambda v:(v>0)-(v<0)
for l in open('data/ties.txt'):
    r=l.split(' R ')[0].split(); ok,up,dn=map(int,r[:3])
    if min(up,dn): continue
    if any(int(r[10+7*k])>1 for k in range(3)): continue
    n[ok]+=1; i,a,b=map(int,r[4:7]); W=[[float(v) for v in r[31+6*k:37+6*k]] for k in range(4)]; sc=W[3]; U=[[float(v) for v in r[11+7*k:17+7*k]] for k in range(3)]
    mid=[float(f32(.5)*(f32(sc[2*k])+f32(sc[2*k+1]))) for k in range(3)]; z=max(sc[2*k+1]-sc[2*k] for k in range(3))
    C=[[((w[2*k]+w[2*k+1])/2-mid[k])/z+.5 for k in range(3)] for w in W[:3]]
    def cell(c,b): return [int(v*2**b) for v in c]
    same=cell(C[1],20)==cell(C[2],20); T[('same20',same)][ok]+=1
    if same:
        for ax in range(3):
            p,q=cell(C[1],21)[ax],cell(C[2],21)[ax]; T[('bit21 axis%d a-b'%ax,sg(p-q))][ok]+=1
        for bb in (21,22,23,24):
            def mk(c):
                g=cell(c,bb); k=0
                for t in range(bb-1,-1,-1):
                    for ax in range(3): k=k*2+(g[ax]>>t&1)
                return k
            T[('morton%d a-b'%bb,sg(mk(C[1])-mk(C[2])))][ok]+=1
    ar=lambda u:(lambda x,y,z:x*y+y*z+z*x)(u[1]-u[0],u[3]-u[2],u[5]-u[4])
    T[('area a-b',sg(ar(U[1])-ar(U[2])))][ok]+=1; T[('area a>i,b>i',ar(U[1])>ar(U[0]),ar(U[2])>ar(U[0]))][ok]+=1
print(n)
for k,v in sorted(T.items(),key=str): print(k,'wrong %d right %d'%tuple(v))
