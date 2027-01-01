"""File 10: every honest first-level 5-fold file (122), nothing chosen by hand, strong L2 (C = 0.003 was the best value in the nested check). Candidate for the second final."""
from wide import *
submission("10_wide122", [], C=.003, base=WIDE); d = pd.read_csv(R + "subs/10_wide122.csv"); print(len(d), d.attrition.min(), d.attrition.max(), int(d.isna().sum().sum()))
