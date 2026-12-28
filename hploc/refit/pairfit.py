from collections import Counter,defaultdict
N=[];cur=None
for l in open('data/pair.txt'):
    r=l.split()
    if r[0]=='N': cur=(r[1:],[]); N.append(cur)
    else: cur[1].append((int(r[0]),int(r[1]),r[2],int(r[3]),float(r[4]),float(r[5]),float(r[6]),int(r[7])))
# compare each closed node with each opened pair-node (n==2) of zero saving: which feature orders them?
T=defaultdict(lambda:[0,0,0])
for h,q in N:
    z=[e for e in q if abs(e[6])<=1e-7*e[5] and e[3]==2]
    for c in z:
        if c[0]: continue
        for o in z:
            if not o[0]: continue
            sg=lambda v:0 if v<0 else 2 if v>0 else 1
            T['opened deeper'][sg(o[1]-c[1])]+=1
            T['opened larger area'][sg(o[4]-c[4])]+=1
            T['opened to the right'][sg((o[2]>c[2])-(o[2]<c[2]))]+=1
            T['opened higher node index'][sg(o[7]-c[7])]+=1
            if o[1]==c[1]:
                T['same depth: larger area'][sg(o[4]-c[4])]+=1; T['same depth: to the right'][sg((o[2]>c[2])-(o[2]<c[2]))]+=1; T['same depth: higher index'][sg(o[7]-c[7])]+=1
for k,v in T.items(): print(k,'less %d equal %d more %d'%tuple(v))
