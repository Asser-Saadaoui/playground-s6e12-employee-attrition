from honest import *
M = [i for i in range(148) if NM[i] not in ("next2060:realmlp", "next2060:glmboost")]; g = lambda *s: [i for i in M if SRC[i] in s]; TK = list(np.where(SRC == "tok")[0]); fo = [i for i in M if "samet:fo10" in NM[i] or NM[i] == "samet:fieldllr_lr"]; sm = [i for i in g("samet") if i not in fo]
show("tokens | nothing but fo10 members", fo, TK); show("tokens | ours", g("ours"), TK); show("tokens | ours + fo10", g("ours") + fo, TK); b46 = g("ours", "mamarin", "dimitrios", "vedant"); show("tokens | 46", b46, TK); show("tokens | 46 + fo10", b46 + fo, TK); show("tokens | 46 + fo10 + next2060 + yekenot", b46 + fo + g("next2060", "yekenot"), TK); show("tokens | 46 + samet", b46 + g("samet"), TK); show("tokens | 46 + giraffe", b46 + g("giraffe"), TK); show("tokens | all", M, TK)
print()
for s in ("mamarin", "dimitrios", "vedant", "next2060", "yekenot", "giraffe", "samet", "jinusun", "goodpjw2008"): show(f"tokens | all without {s}", [i for i in M if SRC[i] != s], TK)
