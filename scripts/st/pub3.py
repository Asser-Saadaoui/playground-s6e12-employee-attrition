"""Public files of other kinds on top of the clean 62: TabPFN-4 (in-context model, test rows predicted from all train rows) and a storyteller network trained from zero."""
import sys, os; from wide import *
J = R + "bank/"; lo = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))); new = {}
if os.path.exists(J + "tabpfn4/submission.csv") and not os.path.exists(J + "tabpfn4/submission.csv.pieces"):
    a, b = pd.read_csv(J + "tabpfn4/oof.csv"), pd.read_csv(J + "tabpfn4/submission.csv"); assert (a.id.to_numpy() == ID).all() and (b.id.to_numpy() == TID).all(); new["TabPFN-4"] = two(lo(a.attrition.to_numpy()), lo(b.attrition.to_numpy()))
f = J + "satokin13m/%s_s6e12_llm9_ensemble_storyteller.csv"
if os.path.exists(f % "test") and not os.path.exists(f % "test" + ".pieces"):
    a, b = pd.read_csv(f % "oof"), pd.read_csv(f % "test"); print(a.columns.tolist(), b.columns.tolist()); c = [x for x in a.columns if x in b.columns and x not in ("id", "fold", "attrition_true", "target", "y")][-1]; va, vb = a[c].to_numpy(float), b[c].to_numpy(float); assert (a.id.to_numpy() == ID).all() and (b.id.to_numpy() == TID).all()
    if va.min() >= 0 and va.max() <= 1: va, vb = lo(va), lo(vb)
    new["storyteller from zero"] = two(va, vb)
if __name__ == "__main__":
    for k, (o, t) in new.items(): print(f"{k}: AUC alone {np.mean([auc(o, fold == j) for j in range(5)]):.6f} folds {[round(auc(o, fold == j), 5) for j in range(5)]} | test spread / train spread {t.std() / o.std():.3f} | closest member {max((np.corrcoef(o, A[:, i])[0, 1], nk[i]) for i in B62)}")
    if len(new) > 1: new["both"] = list(new.values())
    compare(new, C=.01, base=B62)
