"""What does the data say about its generator? (A) label rate, (B) does a synthetic row copy whole pieces of ONE original row?"""
import os, pandas as pd, numpy as np, time
t0 = time.time(); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"; tr = pd.read_csv(R + "data/train.csv"); te = pd.read_csv(R + "data/test.csv"); og = pd.read_csv(R + "original/employee_attrition_hr_2026.csv")
print("original columns in file order:", list(og.columns)); print("train columns in file order   :", list(tr.columns)); y = (tr.attrition == "Yes").to_numpy(); yo = (og.attrition == "Yes").to_numpy() if og.attrition.dtype == object or str(og.attrition.dtype).startswith("str") else og.attrition.to_numpy().astype(bool)
print("Yes rate: original %.5f (%d of %d) | train %.5f ± %.5f" % (yo.mean(), yo.sum(), len(yo), y.mean(), np.sqrt(y.mean() * (1 - y.mean()) / len(y))))
cols = [c for c in tr.columns if c not in ("id", "attrition")]; miss = [c for c in cols if c not in og.columns]; print("columns missing in the original:", miss)
print("\nunique values (original, train), share of train rows whose value exists in the original")
for c in cols:
    a, b = og[c].astype(str), tr[c].astype(str); print(f"  {c:<30}{a.nunique():>6}{b.nunique():>7}   {b.isin(set(a)).mean():.4f}")
# (B) match to the original row(s) that have the same income
vc = og.monthly_income.value_counts(); uni = og[og.monthly_income.map(vc) == 1].sort_values("monthly_income").reset_index(drop=True); pos = pd.Series(np.arange(len(uni)), index=uni.monthly_income); q = tr[tr.monthly_income.isin(pos.index)]; i = pos[q.monthly_income].to_numpy(); j = np.where(i + 1 < len(uni), i + 1, i - 1); print("\nincomes that belong to one original row: %d; train rows with such an income: %d (%.1f %%)" % (len(uni), len(q), 100 * len(q) / len(tr)))
r = []
for c in cols + ["attrition"]:
    if c == "monthly_income": continue
    a, b = q[c].astype(str).to_numpy(), uni[c].astype(str).to_numpy(); r.append((c, (a == b[i]).mean(), (a == b[j]).mean()))
r = pd.DataFrame(r, columns=["column", "same as the income's owner", "same as the next income's owner"]); r["ratio"] = r.iloc[:, 1] / r.iloc[:, 2]; print(r.round(4).to_string(index=False)); print("%.0f s" % (time.time() - t0))
