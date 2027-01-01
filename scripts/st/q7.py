"""Is the token gain the leak through the second-level file fieldllr_lr? Same 39 token columns, different companions."""
from honest import *
M = [i for i in range(148) if NM[i] not in ("next2060:realmlp", "next2060:glmboost")]; g = lambda *s: [i for i in M if SRC[i] in s]
TK = list(np.where(SRC == "tok")[0]); b46 = g("ours", "mamarin", "dimitrios", "vedant"); od = [i for i in M if "samet:fo10" in NM[i]]; lr = [NM.index("samet:fieldllr_lr")]
fl = [i for i in M if "giraffe" in NM[i] and "fieldllr" in NM[i]]; cl = [i for i in M if "giraffe_clean" in NM[i]]; kk = [i for i in M if "_k34_" in NM[i] or "_k52_" in NM[i] or "_k50_" in NM[i]]; k60 = [i for i in M if "k60" in NM[i]]
show("tokens | 46", b46, TK); show("tokens | 46 + four order scores", b46 + od, TK); show("tokens | 46 + fieldllr_lr", b46 + lr, TK); show("tokens | 46 + orders + fieldllr_lr", b46 + od + lr, TK); show("tokens | 46 + giraffe clean_*", b46 + cl, TK); show("tokens | 46 + k34, k50, k52", b46 + kk, TK); show("tokens | 46 + k60", b46 + k60, TK); show("tokens | 46 + giraffe *_fieldllr", b46 + fl, TK)
print(); show("k34, k50, k52 | 46", b46, kk); show("k34, k50, k52 | 46 + orders", b46 + od, kk); show("k60 | 46 + orders + k34, k50, k52", b46 + od + kk, k60); show("clean_* | 46 + orders", b46 + od, cl)
