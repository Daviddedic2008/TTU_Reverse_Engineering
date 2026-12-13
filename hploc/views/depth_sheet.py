# depth_sheet.py dir out.png names... : contact sheet of <dir>/<name>.f32 depth images (near bright, miss dark blue).
import sys, zlib, struct, numpy as np
d, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
tiles = []
for nm in names:
    a = np.fromfile(f"{d}/{nm}.f32", dtype=np.float32)
    s = int(round(len(a) ** 0.5)); a = a.reshape(s, s)
    hit = a >= 0
    img = np.zeros((s, s, 3), np.uint8); img[~hit] = (20, 30, 70)
    if hit.any():
        l = np.log(a[hit] + 1); lo, hi = np.percentile(l, 1), np.percentile(l, 99)
        v = 1 - np.clip((l - lo) / max(hi - lo, 1e-6), 0, 1)
        g = (40 + 215 * v).astype(np.uint8); img[hit] = np.stack([g, g, g], 1)
    img[0, :] = img[-1, :] = img[:, 0] = img[:, -1] = (200, 60, 60)
    tiles.append(img)
cols = 6; s = tiles[0].shape[0]; rows = (len(tiles) + cols - 1) // cols
sheet = np.zeros((rows * (s + 4), cols * (s + 4), 3), np.uint8)
for i, t in enumerate(tiles):
    r, c = divmod(i, cols); sheet[r * (s + 4):r * (s + 4) + s, c * (s + 4):c * (s + 4) + s] = t
raw = b"".join(b"\0" + row.tobytes() for row in sheet)
chunk = lambda t, b: struct.pack(">I", len(b)) + t + b + struct.pack(">I", zlib.crc32(t + b) & 0xffffffff)
open(out, "wb").write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", sheet.shape[1], sheet.shape[0], 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
