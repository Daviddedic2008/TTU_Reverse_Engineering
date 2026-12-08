"""CPU BVH constructor producing SM89-compatible 12-wide Complet + Mode-1 leaf blobs."""

from collections import deque
import math
import random
import struct
from typing import Dict, List, Optional, Sequence, Tuple

Vec3 = Tuple[float, float, float]
Tri = Tuple[Vec3, Vec3, Vec3]
AABB = Tuple[List[float], List[float]]
Ray = Tuple[Vec3, Vec3, float, float]  # (origin, direction, tmin, tmax)


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f2u(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def u2f(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u))[0]


def tri_aabb(tri: Tri) -> AABB:
    """Compute tight float32-safe axis-aligned bounding box for a triangle."""
    v0, v1, v2 = tri
    return (
        [f32(min(v0[a], v1[a], v2[a])) for a in range(3)],
        [f32(max(v0[a], v1[a], v2[a])) for a in range(3)],
    )


def merge_aabb(a: AABB, b: AABB) -> AABB:
    return (
        [min(a[0][i], b[0][i]) for i in range(3)],
        [max(a[1][i], b[1][i]) for i in range(3)],
    )


def _merge_node_aabbs(nodes: Sequence["_BVHNode"]) -> AABB:
    aabb = nodes[0].aabb
    for n in nodes[1:]:
        aabb = merge_aabb(aabb, n.aabb)
    return aabb


def _compute_complet_grid(aabbs: Sequence[AABB]) -> Tuple[List[float], List[int]]:
    """Choose Complet anchor origin (float32) and 8-bit IEEE exponents (ex, ey, ez)."""
    bmin = [f32(min(b[0][a] for b in aabbs)) for a in range(3)]
    bmax = [f32(max(b[1][a] for b in aabbs)) for a in range(3)]
    exps: List[int] = []
    for a in range(3):
        ext = bmax[a] - bmin[a]
        if ext <= 0.0:
            exps.append(0)
        else:
            e = max(1, min(254, math.ceil(math.log2(ext)) + 127))
            if math.ldexp(1.0, e - 127) < ext:
                e += 1
            exps.append(e)
    return bmin, exps


def _quantize_bounds(origin: List[float], exps: List[int], aabb: AABB) -> List[Tuple[int, int]]:
    """Quantize child AABB bounds into 8-bit [lo, hi] grid coordinates."""
    bmin, bmax = aabb
    q: List[Tuple[int, int]] = []
    for a in range(3):
        if exps[a] == 0:
            q.append((0, 0xFF))
            continue
        span = math.ldexp(1.0, exps[a] - 127)
        step = span / 256.0
        lo = max(0, min(255, int(math.floor((bmin[a] - origin[a]) / step))))
        hi = max(lo, min(255, int(math.ceil((bmax[a] - origin[a]) / step)) - 1))
        if origin[a] + (hi + 1) * step < bmax[a] and hi < 255:
            hi += 1
        q.append((lo, hi))
    return q


def encode_mode1_triangle_block(tri: Tri, prim_id: int) -> bytes:
    """Encode one opaque triangle into a 128-byte Mode-1 TTU leaf block (lossless s=0)."""
    v0, v1, v2 = tri
    blk = bytearray(128)
    struct.pack_into("<3f", blk, 0x00, *v0)
    u0 = [f2u(x) for x in v0]
    u1 = [f2u(x) for x in v1]
    u2 = [f2u(x) for x in v2]
    widths = [max(1, ((u1[a] ^ u0[a]) | (u2[a] ^ u0[a])).bit_length()) for a in range(3)]
    px, py, pz = widths
    stride = px + py + pz

    def pack_vertex(ua: Sequence[int]) -> int:
        val = 0
        shift = 0
        for a, w in enumerate(widths):
            val |= (ua[a] & ((1 << w) - 1)) << shift
            shift += w
        return val

    bits = pack_vertex(u1) | (pack_vertex(u2) << stride)
    for off in range(0x0C, 0x74, 4):
        struct.pack_into("<I", blk, off, bits & 0xFFFFFFFF)
        bits >>= 32

    struct.pack_into("<I", blk, 0x74, 0x80000000)  # opaque flag
    struct.pack_into("<I", blk, 0x78, 0x80000000 | (prim_id & 0x7FFFFFFF))
    hdr = (px - 1) | ((py - 1) << 5) | ((pz - 1) << 10) | (0 << 24) | (1 << 29)
    struct.pack_into("<I", blk, 0x7C, hdr)
    return bytes(blk)


class _BVHNode:
    def __init__(self, aabb: AABB, children=None, tri: Optional[Tri] = None, prim_id: Optional[int] = None):
        self.aabb = aabb
        self.children: List[_BVHNode] = children or []
        self.tri = tri
        self.prim_id = prim_id
        self.block_idx = -1
        self.parent_block_idx = -1
        self.parent_slot = 0
        self.leaf_base_block = 0
        self.int_base_block = 0


def _build_12wide_tree(prims: List[Tuple[int, AABB, Tri, List[float]]]) -> _BVHNode:
    """Recursively group primitives into an up-to-12-wide BVH using longest-axis median splits."""
    if len(prims) <= 12:
        children = [_BVHNode(p[1], tri=p[2], prim_id=p[0]) for p in prims]
        return _BVHNode(_merge_node_aabbs(children), children=children)

    groups = [prims]
    while len(groups) < 12 and any(len(g) > 12 for g in groups):
        idx = max(range(len(groups)), key=lambda i: len(groups[i]))
        g = groups.pop(idx)
        cmin = [min(p[3][a] for p in g) for a in range(3)]
        cmax = [max(p[3][a] for p in g) for a in range(3)]
        axis = max(range(3), key=lambda a: cmax[a] - cmin[a])
        g.sort(key=lambda p: p[3][axis])
        mid = len(g) // 2
        groups.append(g[:mid])
        groups.append(g[mid:])

    children = [
        _BVHNode(g[0][1], tri=g[0][2], prim_id=g[0][0]) if len(g) == 1 else _build_12wide_tree(g)
        for g in groups
    ]
    return _BVHNode(_merge_node_aabbs(children), children=children)


def _tree_depth(node: _BVHNode) -> int:
    if node.tri is not None:
        return 0
    return 1 + max(_tree_depth(c) for c in node.children)


def build_bvh(triangles: Sequence[Tri]) -> Tuple[bytes, Dict[str, int]]:
    """Construct and serialize a 12-wide SM89 BVH from CPU triangle geometry.

    Returns (bvh_bytes, stats) where bvh_bytes starts directly at the root Complet (offset 0)
    and uses purely relative block/byte offsets, so it can be uploaded anywhere on GPU.
    """
    if not triangles:
        raise ValueError("build_bvh requires at least 1 triangle")

    prims: List[Tuple[int, AABB, Tri, List[float]]] = []
    for pid, tri in enumerate(triangles):
        tri_f = tuple(tuple(f32(c) for c in v) for v in tri)
        aabb = tri_aabb(tri_f)  # type: ignore[arg-type]
        cent = [(aabb[0][a] + aabb[1][a]) * 0.5 for a in range(3)]
        prims.append((pid, aabb, tri_f, cent))  # type: ignore[arg-type]

    root = _build_12wide_tree(prims)
    depth = _tree_depth(root)

    complets: List[_BVHNode] = [root]
    root.block_idx = 0
    q = deque([root])
    while q:
        node = q.popleft()
        if any(c.tri is None for c in node.children):
            node.int_base_block = len(complets)
            for slot, child in enumerate(node.children):
                if child.tri is None:
                    child.block_idx = len(complets)
                    child.parent_block_idx = node.block_idx
                    child.parent_slot = slot
                    complets.append(child)
                    q.append(child)

    leaf_start_block = len(complets)
    leaf_blocks: List[bytes] = []
    for node in complets:
        leaf_children = [c for c in node.children if c.tri is not None]
        if leaf_children:
            node.leaf_base_block = leaf_start_block + len(leaf_blocks)
            for c in leaf_children:
                assert c.tri is not None and c.prim_id is not None
                leaf_blocks.append(encode_mode1_triangle_block(c.tri, c.prim_id))

    buf = bytearray((len(complets) + len(leaf_blocks)) * 128)
    for node in complets:
        orig, exps = _compute_complet_grid([c.aabb for c in node.children])
        has_int = any(c.tri is None for c in node.children)
        has_leaf = any(c.tri is not None for c in node.children)
        ntype = 0x60 if has_leaf else 0x40
        w0 = ntype | (exps[0] << 8) | (exps[1] << 16) | (exps[2] << 24)
        leaf_rel = (node.leaf_base_block - node.block_idx) * 128 if has_leaf else 0
        if node is root:
            pword, prel = 0xF0000000, 0
        else:
            pword = node.parent_slot << 28
            prel = node.parent_block_idx - node.block_idx
        int_rel = (node.int_base_block - node.block_idx) if has_int else 1

        off = node.block_idx * 128
        struct.pack_into("<I3fIIiI", buf, off, w0, orig[0], orig[1], orig[2], leaf_rel, pword, prel, int_rel)
        for slot in range(12):
            if slot < len(node.children):
                c = node.children[slot]
                qb = _quantize_bounds(orig, exps, c.aabb)
                b6, b7 = (0xFF, 0x81) if c.tri is not None else (0xFF, 0x00)
                w_lo = qb[0][0] | (qb[0][1] << 8) | (qb[1][0] << 16) | (qb[1][1] << 24)
                w_hi = qb[2][0] | (qb[2][1] << 8) | (b6 << 16) | (b7 << 24)
                struct.pack_into("<2I", buf, off + 0x20 + slot * 8, w_lo, w_hi)
            else:
                struct.pack_into("<2I", buf, off + 0x20 + slot * 8, 0, 0x000000FF)

    for idx, lb in enumerate(leaf_blocks):
        pos = (leaf_start_block + idx) * 128
        buf[pos : pos + 128] = lb

    stats = {
        "triangles": len(triangles),
        "complets": len(complets),
        "leaves": len(leaf_blocks),
        "depth": depth,
        "bytes": len(buf),
    }
    return bytes(buf), stats


def moller_trumbore_closest(triangles: Sequence[Tri], ray: Ray) -> Tuple[int, float, float, float]:
    """Exact software closest-hit Möller-Trumbore reference intersector."""
    ro, rd, tmin, tmax = ray
    best_t = tmax
    best_pid = -1
    best_u, best_v = 0.0, 0.0
    for pid, (v0, v1, v2) in enumerate(triangles):
        e1 = (v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2])
        e2 = (v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2])
        pvec = (rd[1] * e2[2] - rd[2] * e2[1], rd[2] * e2[0] - rd[0] * e2[2], rd[0] * e2[1] - rd[1] * e2[0])
        det = e1[0] * pvec[0] + e1[1] * pvec[1] + e1[2] * pvec[2]
        if abs(det) < 1e-12:
            continue
        inv_det = 1.0 / det
        tvec = (ro[0] - v0[0], ro[1] - v0[1], ro[2] - v0[2])
        u = (tvec[0] * pvec[0] + tvec[1] * pvec[1] + tvec[2] * pvec[2]) * inv_det
        if u < 0.0 or u > 1.0:
            continue
        qvec = (tvec[1] * e1[2] - tvec[2] * e1[1], tvec[2] * e1[0] - tvec[0] * e1[2], tvec[0] * e1[1] - tvec[1] * e1[0])
        v = (rd[0] * qvec[0] + rd[1] * qvec[1] + rd[2] * qvec[2]) * inv_det
        if v < 0.0 or u + v > 1.0:
            continue
        t = (e2[0] * qvec[0] + e2[1] * qvec[1] + e2[2] * qvec[2]) * inv_det
        if tmin <= t <= best_t:
            best_t = t
            best_pid = pid
            best_u, best_v = u, v
    return best_pid, best_t, best_u, best_v


def make_scene(name: str = "demo", num_tris: int = 200) -> Tuple[List[Tri], List[Ray]]:
    """Create sample 3D scenes and test rays for BVH + TTU verification."""
    if name == "unit":
        tris: List[Tri] = [((-1.0, -1.0, 0.0), (2.0, -1.0, 0.0), (-1.0, 2.0, 0.0))]
        rays: List[Ray] = [
            ((0.0, 0.0, -1.0), (0.0, 0.0, 1.0), 0.001, 100.0),
            ((1.5, -0.5, -1.0), (0.0, 0.0, 1.0), 0.001, 100.0),
            ((10.0, 10.0, -1.0), (0.0, 0.0, 1.0), 0.001, 100.0),
        ]
        return tris, rays

    if name == "demo":
        rng = random.Random(42)
        tris = []
        cols = 20
        for i in range(num_tris):
            cx = (i % cols) * 3.1 - 30.0
            cy = (i // cols) * 2.7 - 12.0
            cz = ((i * 7) % 11) * 0.4 - 2.0
            v0 = (cx + rng.uniform(-0.3, 0.3), cy + rng.uniform(-0.3, 0.3), cz)
            v1 = (cx + 1.8 + rng.uniform(-0.2, 0.2), cy + rng.uniform(-0.2, 0.4), cz + rng.uniform(-0.5, 0.5))
            v2 = (cx + rng.uniform(-0.2, 0.4), cy + 1.6 + rng.uniform(-0.2, 0.2), cz + rng.uniform(-0.5, 0.5))
            tris.append((v0, v1, v2))
        # Append overlapping near/far pair to verify closest-hit selection.
        tris.append(((-0.5, -0.5, 4.0), (1.5, -0.5, 4.0), (-0.5, 1.5, 4.0)))
        tris.append(((-0.5, -0.5, 1.5), (1.5, -0.5, 1.5), (-0.5, 1.5, 1.5)))

        sample_ids = sorted({0, max(0, num_tris // 8), max(0, num_tris // 3), max(0, num_tris // 2), max(0, num_tris - 1)})
        rays = []
        for idx in sample_ids:
            v0, v1, v2 = tris[idx]
            px = (v0[0] + v1[0] + v2[0]) / 3.0
            py = (v0[1] + v1[1] + v2[1]) / 3.0
            rays.append(((px, py, -10.0), (0.0, 0.0, 1.0), 0.001, 100.0))
        # Near vs far overlapping ray (hits final appended near tri).
        rays.append(((0.2, 0.2, -10.0), (0.0, 0.0, 1.0), 0.001, 100.0))
        # Oblique diagonal ray toward tri 1 (if present).
        v0, v1, v2 = tris[min(1, len(tris) - 1)]
        cx = (v0[0] + v1[0] + v2[0]) / 3.0
        cy = (v0[1] + v1[1] + v2[1]) / 3.0
        cz = (v0[2] + v1[2] + v2[2]) / 3.0
        rays.append(((cx - 2.0, cy - 1.0, cz - 5.0), (0.4, 0.2, 1.0), 0.001, 100.0))
        # Clear misses.
        rays.extend([
            ((500.0, 500.0, -10.0), (0.0, 0.0, 1.0), 0.001, 100.0),
            ((-200.0, 0.0, -10.0), (0.0, 0.0, 1.0), 0.001, 100.0),
        ])
        return tris, rays

    raise ValueError(f"Unknown scene '{name}' (expected 'demo' or 'unit')")
