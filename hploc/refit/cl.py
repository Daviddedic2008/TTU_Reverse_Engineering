# collapse lab: loads dumped nodes, tries opening rules
import sys
def load(fn):
    N=[];cur=None
    for l in open(fn):
        r=l.split()
        if r[0]=='N': cur=dict(id=int(r[1]),n=int(r[2]),ok=int(r[3]),k=int(r[4]),t={}); N.append(cur)
        else: cur['t'][int(r[0])]=(int(r[1]),float(r[2]),float(r[3]),float(r[4]),int(r[5]))
    for c in N: c['open']=frozenset(h for h,e in c['t'].items() if e[4]==0)
    return N
def dep(h): return h.bit_length()-1
