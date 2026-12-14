"""Meshes for the scene generators: downloads the Stanford dragon once and reads ASCII PLY / raw text."""
import os, tarfile, urllib.request, numpy as np

URL = "http://graphics.stanford.edu/pub/3Dscanrep/dragon/dragon_recon.tar.gz"

def fetch_dragon(scene_dir):
    """Stanford dragon_vrip.ply (871K triangles) under <scene_dir>/downloads/dragon/, downloaded once."""
    d = os.path.join(scene_dir, "downloads", "dragon")
    ply = os.path.join(d, "dragon_vrip.ply")
    if not os.path.exists(ply):
        os.makedirs(d, exist_ok=True)
        tgz = os.path.join(d, "dragon_recon.tar.gz")
        if not os.path.exists(tgz):
            print("downloading", URL); urllib.request.urlretrieve(URL, tgz)
        with tarfile.open(tgz) as t:  # extract only the one mesh, by name, into d
            m = next(m for m in t.getmembers() if m.isfile() and m.name.endswith("/dragon_vrip.ply"))
            with t.extractfile(m) as src, open(ply, "wb") as dst: dst.write(src.read())
    return ply

def load_ply(path):  # ASCII PLY: vertex x y z ..., faces "3 a b c"
    with open(path, "rb") as f:
        nv = nf = 0
        while (line := f.readline().strip()) != b"end_header":
            w = line.split()
            if w[:2] == [b"element", b"vertex"]: nv = int(w[2])
            if w[:2] == [b"element", b"face"]: nf = int(w[2])
        rest = f.read().split(b"\n")
    v = np.array([r.split()[:3] for r in rest[:nv]], np.float32)
    fc = np.array([r.split()[1:4] for r in rest[nv:nv + nf]], np.int64)
    return v[fc]


def load_mesh(path):  # (n, 3, 3) float32 triangles from .ply or raw text (9 floats per line)
    return load_ply(path) if path.endswith(".ply") else np.loadtxt(path, np.float32).reshape(-1, 3, 3)
