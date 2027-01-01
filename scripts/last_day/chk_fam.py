"""Same families in the notebook as in file 15?"""
import json, re, os
src = open("t5_shrink.py").read(); g = {}; exec(src[src.index("def famof"):src.index("fam = np.array")], g); names = json.load(open("X14.json")); fam = {k: g["famof"](k) for k in names}
for f in dict.fromkeys(fam.values()): print(f, sum(v == f for v in fam.values()), "|", ", ".join(k.split(":")[-1] for k, v in fam.items() if v == f), "\n")
nb = open("build_nb.py").read(); a = nb.index("def family(k):"); b = nb.index('FAMILIES = ["gpt2"'); h = {}; exec(nb[a:b].replace("{{", "{").replace("}}", "}"), h)
ren = {"reader3": "ours:distilgpt2_reader", "gpt2_bag19": "ours:gpt2_19_readers", "small28": "ours:small_28_networks"}; print("different:", [(k, v, h["family"](ren.get(k, k))) for k, v in fam.items() if h["family"](ren.get(k, k)) != {"lin": "linear"}.get(v, v)])
