"""Download files of a Kaggle dataset over several connections, with resume. fast_dataset.py owner/dataset outdir file1,file2 [connections]"""
import json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
import requests
data, out, names, conns = sys.argv[1], sys.argv[2], sys.argv[3].split(","), int(sys.argv[4]) if len(sys.argv) > 4 else 8
PIECE = 1 << 19; lock = threading.Lock(); os.makedirs(out, exist_ok=True)
TOKEN = open(os.path.expanduser("~/.kaggle/access_token")).read().strip()
def link(name):
    """Kaggle answers with the address of the storage server: ask for the address only, not for the file"""
    r = requests.get(f"https://www.kaggle.com/api/v1/datasets/download/{data}/{quote(name, safe="")}", headers={"Authorization": f"Bearer {TOKEN}"}, allow_redirects=False, timeout=(10, 30), stream=True); r.close(); assert r.status_code in (301, 302, 303, 307), f"HTTP {r.status_code}"; return r.headers["Location"]
for name in names:
    dst = os.path.join(out, os.path.basename(name)); side = dst + ".pieces"; t0 = time.time(); url = {name: link(name)}
    h = requests.get(url[name], headers={"Range": "bytes=0-0"}, timeout=(10, 30)); h.raise_for_status(); size = int(h.headers["Content-Range"].split("/")[1]); count = -(-size // PIECE)
    done = set(json.load(open(side))) if os.path.exists(side) and os.path.exists(dst) and os.path.getsize(dst) == size else set()
    if not done: open(dst, "wb").truncate(size)
    fd = os.open(dst, os.O_WRONLY); start = len(done)
    def piece(i):
        a, b = i * PIECE, min(size, (i + 1) * PIECE) - 1
        for attempt in range(12):
            try:
                q = requests.get(url[name], headers={"Range": f"bytes={a}-{b}"}, timeout=(10, 40))
                if q.status_code in (400, 403):
                    with lock: url[name] = link(name)
                    continue
                q.raise_for_status(); assert q.status_code == 206 and len(q.content) == b - a + 1; os.pwrite(fd, q.content, a)
                with lock: done.add(i); json.dump(sorted(done), open(side, "w"))
                return
            except Exception: time.sleep(1 + attempt)
        raise RuntimeError(f"piece {i} of {name} failed")
    with ThreadPoolExecutor(conns) as ex: list(ex.map(piece, [i for i in range(count) if i not in done]))
    os.close(fd); os.remove(side); s = time.time() - t0; print(f"{name}: {size / 1e6:.1f} MB, complete, {s:.0f} s, {(count - start) * PIECE / 1e3 / s:.0f} kB/s", flush=True)
