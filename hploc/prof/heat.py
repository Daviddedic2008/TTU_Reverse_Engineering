# heat.py <raw prefix> <out.png>: per view, left the shaded scene, right where QPLOC does more work than fast trace (blue less, red more). Grey = same.
import sys, glob, zlib, struct, numpy as np
P = 384; rows = []
for i in range(8):
    try: a = np.fromfile(f"{sys.argv[1]}_{i}.raw", np.float32).reshape(3, P, P)
    except FileNotFoundError: break
    s = np.repeat((a[0] ** 0.6)[..., None], 3, 2); d = a[1] - a[2]; x = np.clip(d / 60, -1, 1)[..., None]
    base = s * 0.55 + 0.12; red, blue = np.array([0.95, 0.15, 0.1]), np.array([0.1, 0.35, 0.95]); m = np.abs(x) ** 0.7
    h = base * (1 - m) + np.where(x > 0, red, blue) * m; rows.append(np.concatenate([s, h], 1)); print(f"view {i}: ours {a[1].mean():.1f} theirs {a[2].mean():.1f} per pixel ({100*(a[1].mean()/a[2].mean()-1):+.0f}%), worst 5% of pixels hold {100*np.sort(np.maximum(d,0).ravel())[-P*P//20:].sum()/np.maximum(d,0).sum():.0f}% of the excess")
if len(rows) % 2: rows.append(np.zeros_like(rows[0]))
im = np.concatenate([np.concatenate(rows[k:k + 2], 1) for k in range(0, len(rows), 2)], 0); b = (np.clip(im, 0, 1) * 255).astype(np.uint8); H, W = b.shape[:2]
c = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
open(sys.argv[2], "wb").write(b"\x89PNG\r\n\x1a\n" + c(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)) + c(b"IDAT", zlib.compress(b"".join(b"\0" + r.tobytes() for r in b), 6)) + c(b"IEND", b""))
