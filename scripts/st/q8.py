"""Which idea inside the GIRAFFE trees carries the new evidence: surprise of a label-free network (k34), word pieces (k50) or distance to the 5,000 original rows (k52)?"""
from honest import *
M = [i for i in range(148) if NM[i] not in ("next2060:realmlp", "next2060:glmboost")]; g = lambda *s: [i for i in M if SRC[i] in s]; has = lambda *w: [i for i in M if any(v in NM[i] for v in w)]
b46 = g("ours", "mamarin", "dimitrios", "vedant"); od = [i for i in M if "samet:fo10" in NM[i]]; sa = [i for i in g("samet") if "fo10" not in NM[i] and "fieldllr" not in NM[i]]; nx = g("next2060", "yekenot"); B = b46 + od + sa + nx
k34, k50, k52, ph = has("_k34_"), has("_k50_"), has("_k52_"), has("pure_hier"); print({k: [NM[i] for i in v] for k, v in dict(k34=k34, k50=k50, k52=k52, ph=ph).items()}, "\n")
show("k34 | base", B, k34); show("k50 | base", B, k50); show("k52 | base", B, k52); show("pure_hier | base", B, ph)
print(); show("k34 | base + k50, k52, ph", B + k50 + k52 + ph, k34); show("k50 | base + k34, k52, ph", B + k34 + k52 + ph, k50); show("k52 | base + k34, k50, ph", B + k34 + k50 + ph, k52); show("pure_hier | base + k34, k50, k52", B + k34 + k50 + k52, ph)
print(); show("jinusun, goodpjw | base + all k, ph", B + k34 + k50 + k52 + ph, g("jinusun", "goodpjw2008")); show("vedant GPT-2 | everything else", [i for i in B + k34 + k50 + k52 + ph if SRC[i] != "vedant"], g("vedant")); show("gpt2 masaya | base", B, [i for i in M if "masaya" in NM[i] or "gpt2" in NM[i] and SRC[i] != "vedant"])
import pandas as pd
print(); P = [i for i in B + k34 + k50 + k52 + ph]; r = []
for i in P:
    p, w, sw, a, sa_, _ = evidence([j for j in P if j != i], [i]); r.append((NM[i], w, sw, a))
print(pd.DataFrame(r, columns=["member", "within", "se", "across"]).sort_values("within", ascending=False).head(22).round(1).to_string(index=False))
