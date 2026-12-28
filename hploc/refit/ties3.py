from collections import defaultdict
T=defaultdict(lambda:[0,0]); D=defaultdict(list)
for l in open('data/ties.txt'):
    p,q=l.split(' R '); r=p.split(); a,b,s,side,dep,rnd,hb=map(int,q.split()); ok,up,dn,sc=map(int,r[:4]); i,x,y,m,t=map(int,r[4:9])
    if min(up,dn): continue
    D[(sc,a,b,s,side,hb)].append((ok,rnd,i,x,y,m))
    nl=s-a+1; nr=b-s; n=b-a+1
    for k,v in dict(side=side,rnd=rnd,equalkeys=hb<32,hb=hb,apar=a&1,bpar=b&1,spar=s&1,bigger=(nl>nr)-(nl<nr),n=min(n,40)//4*4,dep=min(dep,30)).items(): T[(k,v)][ok]+=1
for k,v in sorted(T.items(),key=str): print(k,v)
for k,v in sorted(D.items()):
    if len(v)>=3: print(k,v)
