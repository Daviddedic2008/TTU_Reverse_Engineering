# scenes.py [names...]: downloads the benchmark's scenes and converts them to scenes/<name>.bin (float32, 9 per triangle). Needs only Python 3.
# Every result is checked against the SHA-256 of the file our own numbers were measured with. Finished scenes are skipped; an interrupted download resumes.
import hashlib, io, os, sys, tarfile, time, urllib.request, zipfile
from array import array
MCGUIRE = "https://casual-effects.com/g3d/data10/research/model/"
SCENES = {  # url, mesh inside the archive, sha256 of the .bin
    "dragon": ("http://graphics.stanford.edu/pub/3Dscanrep/dragon/dragon_recon.tar.gz", "dragon_vrip.ply", "a3cd6780c8d6e7edaf38c30ffd098aa54354c054f33d966db13f9e2478b4bc07"),
    "hairball": (MCGUIRE + "hairball/hairball.zip", "hairball.obj", "db8e91c15cfc2a99f5fcc9a300cb4b16b5f7bedcd17d8d68562d5f83302b15d1"),
    "bistro": (MCGUIRE + "bistro/Exterior.zip", "exterior.obj", "b4f7cb8e2a5c62e69fd54760d123c4e149f5b7b99a0dd11d7c2ac620c30a146e"),
    "powerplant": (MCGUIRE + "powerplant/powerplant.zip", "powerplant.obj", "9c6d5cd554dad56795c41cc817804e400e97f5810a4353b457467c209804d1de"),
    "sanmiguel": (MCGUIRE + "San_Miguel/San_Miguel.zip", "san-miguel.obj", "f51919929154e8b86cc9de1eecc113689026ffa14dc85e99073baec2f704c674")}
os.chdir(os.path.dirname(os.path.abspath(__file__))); os.makedirs("scenes/downloads", exist_ok=True)

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 24): h.update(b)
    return h.hexdigest()

def download(url, path):
    for attempt in range(20):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0", **({"Range": f"bytes={have}-"} if have else {})})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206: have = 0  # no resume: start again
                total = have + int(r.headers["Content-Length"])
                with open(path, "ab" if have else "wb") as f:
                    while b := r.read(1 << 20):
                        f.write(b); have += len(b); print(f"\r  {have >> 20} / {total >> 20} MB ", end="", flush=True)
            if have == total: print(); return
        except urllib.error.HTTPError as e:
            if e.code == 416: return  # already complete
            print(f"\n  {e}")
        except OSError as e: print(f"\n  {e}")
        time.sleep(3)
    sys.exit(f"could not download {url}")

def obj(f):  # polygons as triangle fans
    v, out = [], array("f")
    for line in f:
        if line.startswith(b"v "): v.append(tuple(map(float, line.split()[1:4])))
        elif line.startswith(b"f "):
            i = [int(t.split(b"/")[0]) for t in line.split()[1:]]; i = [k - 1 if k > 0 else len(v) + k for k in i]  # negative: counted back from here
            for k in range(1, len(i) - 1): out.extend(v[i[0]]); out.extend(v[i[k]]); out.extend(v[i[k + 1]])
    return out

def ply(f):  # ASCII: x y z ..., then "3 a b c"
    n = {}
    while (line := f.readline().split()) != [b"end_header"]:
        if line[0] == b"element": n[line[1]] = int(line[2])
    v = [tuple(map(float, f.readline().split()[:3])) for _ in range(n[b"vertex"])]; out = array("f")
    for _ in range(n[b"face"]):
        for k in f.readline().split()[1:4]: out.extend(v[int(k)])
    return out

for name in sys.argv[1:] or SCENES:
    url, mesh, want = SCENES[name]; dst = f"scenes/{name}.bin"; src = "scenes/downloads/" + url.rsplit("/", 1)[1]
    if os.path.exists(dst) and sha(dst) == want: print(f"{name}: ready"); continue
    print(f"{name}: {url}"); download(url, src); t = time.time(); print("  converting (up to a few minutes)", flush=True)
    if src.endswith(".zip"):
        with zipfile.ZipFile(src) as z, z.open(mesh) as f: tris = obj(f)
    else:
        with tarfile.open(src) as z: tris = ply(io.BufferedReader(z.extractfile(next(m for m in z if m.name.endswith("/" + mesh)))))
    with open(dst, "wb") as f: tris.tofile(f)
    if sha(dst) != want: sys.exit(f"{dst} is not the file we benchmarked with (wrong SHA-256): delete {src} and try again")
    os.remove(src); print(f"  {len(tris) // 9} triangles, checked, {time.time() - t:.0f} s")
