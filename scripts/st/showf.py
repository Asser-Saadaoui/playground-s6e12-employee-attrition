import numpy as np
n=["46","46 + next2060, yekenot","+ samet","+ k34, k52","+ all giraffe","+ tokens","+ jinusun, goodpjw"];R=[np.load(f'fcv_{j}.npy') for j in range(7)]
print("%-26s %-42s %s"%("members","whole folds: AUC, gain over 46 (parts)","random split: AUC, gain"))
for j in range(7):d=(R[j]-R[0])*1e5;print("%-26s %.6f %+6.1f %-26s %.6f %+6.1f"%(n[j],R[j][0].mean(),d[0].mean(),d[0].round(0).astype(int).tolist(),R[j][1].mean(),d[1].mean()))
