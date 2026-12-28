# order.py <logs>: bounce / camera / shadow time of every child order, against our tree as built and against fast build
import sys, re, collections, statistics as S
T = collections.defaultdict(list); bad = collections.Counter(); names = []
for f in sys.argv[1:]:
    for v, s, t, ms, d in re.findall(r"BOUNCE (\S+) (\S+) (\S+) rays \d+ hits \d+ ms ([\d.]+) differ (\d+)", open(f).read()): T[t, s.rstrip("0123456789"), v, s].append(float(ms)); bad[t] += int(d); names += [t] * (t not in names)
def tot(t, k, v=None): return sum(S.mean(x) for q, x in T.items() if q[0] == t and q[1] == k and v in (None, q[2]))
V = list(dict.fromkeys(q[2] for q in T)); print("tree               wrong | bounce ms  vs ours  vs fast | camera vs ours | shadow vs ours | bounce vs fast by view: " + " ".join(V))
for t in names: print(f"{t:18s} {bad[t]:5d} | {tot(t,'bounce'):8.3f} {100*(tot(t,'bounce')/tot('qploc','bounce')-1):+7.1f}% {100*(tot(t,'bounce')/tot('optix_fast_build','bounce')-1):+7.1f}% | {100*(tot(t,'primary')/tot('qploc','primary')-1):+7.1f}% | {100*(tot(t,'shadow')/tot('qploc','shadow')-1):+7.1f}% | " + " ".join(f"{100*(tot(t,'bounce',v)/tot('optix_fast_build','bounce',v)-1):+6.1f}" for v in V))
