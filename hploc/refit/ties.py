from collections import Counter,defaultdict
R=[l.split() for l in open('data/ties.txt')]
rows=[]
for r in R:
    ok,up,dn=map(int,r[:3])
    if min(up,dn): continue
    i,a,b,m,t=map(int,r[4:9]); c=[]
    for k in range(3):
        o=10+7*k; c.append((int(r[o]),[float(x) for x in r[o+1:o+7]]))
    rows.append((ok,i,a,b,m,t,float(r[9]),c))
def flat(bx): return sum(bx[2*k]==bx[2*k+1] for k in range(3))
def un(p,q): return [min(p[k],q[k]) if k%2==0 else max(p[k],q[k]) for k in range(6)]
def area(b):
    x,y,z=b[1]-b[0],b[3]-b[2],b[5]-b[4]; return x*y+y*z+z*x
def g(p,q):
    s=[]
    for k in range(3):
        a=(p[2*k]+p[2*k+1])/2; b=(q[2*k]+q[2*k+1])/2
        A=int(a*256);B=int(b*256);d=A^B
        if not d: s.append(0);continue
        h=1<<(d.bit_length()-1); t=lambda v:min(v%h,h-v%h); s.append(2*h*min(t(A),t(B))/65536)
    return s
T=defaultdict(lambda:[0,0])
def add(n,v,ok): T[(n,str(v))][ok]+=1
for ok,i,a,b,m,t,cost,c in rows:
    ua,ub=un(c[0][1],c[1][1]),un(c[0][1],c[2][1]); Aa,Ab=area(ua),area(ub); ga,gb=g(c[0][1],c[1][1]),g(c[0][1],c[2][1])
    add('sides',(a>i,b>i),ok); add('m',m,ok); add('target',t,ok); add('dist',(a-b),ok); add('sameArea',Aa==Ab,ok); add('area chosen<other',Aa<Ab,ok)
    add('grid sum sign',(sum(ga)>sum(gb))-(sum(ga)<sum(gb)),ok); add('exact total sign',((Aa+sum(ga))>(Ab+sum(gb)))-((Aa+sum(ga))<(Ab+sum(gb))),ok); add('leafs',tuple(x[0]==1 for x in c),ok)
    aa,ab=area(c[1][1]),area(c[2][1]); add('partner area sign',(aa>ab)-(aa<ab),ok); add('i parity/a/b',(i&1,a&1,b&1),ok)
print(len(rows))
for k,v in sorted(T.items()): print(k[0],k[1],'wrong',v[0],'right',v[1])
