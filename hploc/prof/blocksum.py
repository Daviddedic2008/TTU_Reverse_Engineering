# blocksum.py <dump>...: order-independent checksum of a dumped QPLOC tree's triangle blocks (they hold no addresses), and how many blocks each complet's leaves take.
import sys, numpy as np
for p in sys.argv[1:]:
    w = np.fromfile(p, dtype=np.uint32).reshape(-1, 32); n = len(w); isC = np.zeros(n, bool); starts = []; cur = np.array([0]); USED = w[0, 9] >> 16 & 0xff
    while len(cur):
        isC[cur] = True; r1 = w[cur][:, 9:32:2]; used = (r1 >> 16 & 0xff) == USED; leaf = used & (r1 >> 24 != 0); ints = (used & ~leaf).sum(1)
        l = leaf.any(1); starts.append(cur[l] + w[cur[l], 4].astype(np.int32) // 128); k = ints > 0; b = cur[k] + w[cur[k], 7].astype(np.int32); c = ints[k]
        cur = np.repeat(b, c) + (np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)) if k.any() else np.array([], int)
    B = w[~isC]; m = np.random.default_rng(7).integers(1, 2**63, 32, dtype=np.uint64) | np.uint64(1)
    h = (B.astype(np.uint64) * m).sum(1, dtype=np.uint64); h ^= h >> np.uint64(29); h *= np.uint64(0xBF58476D1CE4E5B9); h ^= h >> np.uint64(32)
    s = np.sort(np.concatenate(starts)); mark = np.sort(np.concatenate([s, np.flatnonzero(isC), [n]])); ln = mark[np.searchsorted(mark, s, side="right")] - s
    print(f"complets {isC.sum()}, blocks {len(B)} (runs cover {ln.sum()}), checksum {int(h.sum(dtype=np.uint64)):016x} | nodes over 8 blocks {(ln > 8).sum()} ({100*(ln > 8).sum()/isC.sum():.1f}% of all), blocks past the 8th {np.maximum(ln - 8, 0).sum()}, blocks in such nodes {ln[ln > 8].sum()}, most {ln.max()}")
