"""File 09: the 62 first-level files that were all made on the same 5 folds. C = 0.01 was the best of 7 values in the nested check."""
from wide import *
submission("09_clean62", [], C=.01, base=B62); d = pd.read_csv(R + "subs/09_clean62.csv"); print(len(d), d.attrition.min(), d.attrition.max(), d.isna().sum().sum()); print(pd.Series([nk[i].split(":")[0] for i in B62]).value_counts().to_dict())
