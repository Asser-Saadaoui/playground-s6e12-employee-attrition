"""The public GPT-2 readers on the clean 62: which are inside, what each is worth, and does Masaya Kawamata's add anything? python gpts.py 0|1|2"""
from gate import *
g3 = [i for i, k in enumerate(nk) if "gpt2" in k]; inside = [nk[i] for i in g3 if i in B62]
M = R + "bank/masayakawamata_s6e12-gpt2-small-five-fold-predictions/"; lo = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
j = int(sys.argv[1])
if j == 0:
    print("GPT-2 files in the stack of 62:", inside, "| outside:", [nk[i] for i in g3 if i not in B62], "| next2060 inside:", [nk[i] for i in B62 if nk[i].startswith("next2060")], flush=True)
    o = pd.read_csv(M + "oof_predictions.csv"); t = pd.read_csv(M + "test_predictions.csv"); f5 = lo(t[[f"fold_{k}" for k in range(5)]].to_numpy()).mean(1); print("same folds as ours:", bool((o.fold.to_numpy() == fold).all()), "| alone", round(np.mean([auc(lo(o.attrition.to_numpy()), fold == k) for k in range(5)]), 6), flush=True)
    m = two(lo(o.attrition.to_numpy()), f5); gate("+ GPT-2 of Masaya Kawamata", [m])
else:
    for i in [i for i in g3 if i in B62][j - 1::2]:
        base = [b for b in B62 if b != i]; gate("worth of " + nk[i], [(np.asarray(A[:, i]), np.asarray(B[:, i]))], base=base, seeds=(None, 7))
