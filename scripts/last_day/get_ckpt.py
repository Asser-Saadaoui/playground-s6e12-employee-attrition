"""Download one file of a public Kaggle dataset at a fixed version (no login needed). python get_ckpt.py owner/dataset file version out"""
import sys, os, io, time, zipfile, hashlib, requests
ds, name, ver, out = sys.argv[1:5]; t0 = time.time()
for k in range(4):
    try:
        r = requests.get(f"https://www.kaggle.com/api/v1/datasets/download/{ds}/{name}", params={"datasetVersionNumber": ver}, timeout=60, stream=True); r.raise_for_status()
        b = b"".join(r.iter_content(1 << 16)); break
    except Exception as e: print("again:", str(e)[:150], flush=True); time.sleep(3)
else: sys.exit("failed")
if zipfile.is_zipfile(io.BytesIO(b)) and not name.endswith(".npz"):
    with zipfile.ZipFile(io.BytesIO(b)) as z: b = z.read(name)
open(out + ".part", "wb").write(b); os.replace(out + ".part", out); print(os.path.basename(out), f"{len(b)/1e6:.1f} MB", hashlib.sha256(b).hexdigest(), f"{time.time()-t0:.0f} s", flush=True)
