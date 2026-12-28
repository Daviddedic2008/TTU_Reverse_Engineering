from collections import defaultdict
import sys,math
T=defaultdict(lambda:[0,0]); n0=[0,0]; ex=[]
def un(p,q): return [min(p[k],q[k]) if k%2==0 else max(p[k],q[k]) for k in range(6)]
def area(b):
    x,y,z=b[1]-b[0],b[3]-b[2],b[5]-b[4]; return x*y+y*z+z*x
def grid(p,q):
    out=[]
    for k in range(3):
        A=int((p[2*k]+p[2*k+1])*2**9);B=int((q[2*k]+q[2*k+1])*2**9);d=A^B
        if not d: out.append((0,0)); continue
        h=1<<(d.bit_length()-1); t=lambda v:min(v%h,h-v%h); out.append((2*h/1024,min(t(A),t(B))/1024))
    return out
for fn in ('data/ties_3e-7.txt',):
  for l in open(fn):
    p,q=l.split(' R '); r=p.split(); a,b,s,side,dep,rnd,hb=map(int,q.split()); ok,up,dn,sc=map(int,r[:4]); i,x,y,m,t=map(int,r[4:9])
    if min(up,dn) or rnd or b-a+1>16: continue
    c=[(int(r[10+7*k]),[float(v) for v in r[11+7*k:17+7*k]]) for k in range(3)]
    if any(v[0]>1 for v in c): continue
    if b-a+1!=m: continue
    n0[ok]+=1
    ga,gb=grid(c[0][1],c[1][1]),grid(c[0][1],c[2][1]); Aa,Ab=area(un(c[0][1],c[1][1])),area(un(c[0][1],c[2][1]))
    ca=Aa+sum(L*t for L,t in ga); cb=Ab+sum(L*t for L,t in gb)
    f=lambda v:(v>0)-(v<0)
    nl=s-a+1
    feats=dict(unrounded=f(ca-cb),area=f(Aa-Ab),allzero=(Aa==Ab and ca==Aa and cb==Ab),sidei=(i<nl,x<nl,y<nl),order=(x>i)+(y>i),pi=(a+i)%2,px=(a+x)%2,py=(a+y)%2,xory=bin((a+x)^(a+y)).count('1'),top=((a+x)^(a+y)).bit_length(),m=m,nl=nl,eq=hb<32,maxLa=int(math.log2(max(max(L for L,t in ga),1))),maxLb=int(math.log2(max(max(L for L,t in gb),1))),parity=side,d=x-y)
    for k,v in feats.items(): T[(k,v)][ok]+=1
    if feats['allzero'] : ex.append((ok,a,b,s,i,x,y,m))
print(n0)
for k,v in sorted(T.items(),key=str): print(k,v)
print('pure area ties'); 
for e in ex[:60]: print(e)
print('=== detail')
nw=nr=0
for l in open('data/ties_3e-7.txt'):
    p,q=l.split(' R '); r=p.split(); a,b,s,side,dep,rnd,hb=map(int,q.split()); ok,up,dn,sc=map(int,r[:4]); i,x,y,m,t=map(int,r[4:9])
    if min(up,dn) or rnd or b-a+1>16 or b-a+1!=m: continue
    c=[(int(r[10+7*k]),[float(v) for v in r[11+7*k:17+7*k]]) for k in range(3)]
    if any(v[0]>1 for v in c): continue
    ga,gb=grid(c[0][1],c[1][1]),grid(c[0][1],c[2][1]); Aa,Ab=area(un(c[0][1],c[1][1])),area(un(c[0][1],c[2][1])); C=float(r[9])*2**48
    ca=Aa+sum(L*t for L,t in ga); cb=Ab+sum(L*t for L,t in gb)
    if ca!=cb: continue
    if ok and nr>=12: continue
    if ok: nr+=1
    else: nw+=1
    o=[c[0][1][2*k]//64*64 for k in range(3)]
    sh=lambda b:' '.join('%g:%g'%(b[2*k]-o[k],b[2*k+1]-o[k]) for k in range(3))
    print('RIGHT' if ok else 'WRONG','up',up,'dn',dn,'cost',C,'i',i,'chosen',x,'other',y,'of',m,'|',' | '.join(sh(v[1]) for v in c),'| area',Aa,Ab,'grid',ga,gb)
