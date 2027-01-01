"""The new public files, one place for both tests"""
import glob, os
def files(R):
    N = R + "bank_new/"; F = {}
    for k, tag in dict(ga2m_k5="glm_ga2m_k5", ga2m_k15="glm_ga2m_k15", ga2m_k40="glm_ga2m_k40", **{"gam_c0.1": "gam_c0.1"}, gamboost_l4="gamboost_l4_lgb", realmlp_raw="realmlp_raw", realmlp_tok="realmlp_tok", xgb_te_d3="xgb_te_d3", xgb_te_d3_pairte1="xgb_te_d3_pairte1", lgb_te_l3_pairte1="lgb_te_l3_pairte1", lgb_te_l3_pairte6="lgb_te_l3_pairte6").items(): F["areebbb:" + tag] = (N + f"areebbb/oof_{k}.npy", N + f"areebbb/test_{k}.npy")
    for k in ("causal_hr", "dec_first", "rev_csv", "causal_hr_wllr", "dec_first_wllr", "rev_csv_wllr"): F["k32:gentf_" + k] = (N + f"k32fix/fix_{k}_oof.npy", N + f"k32fix/fix_{k}_test.npy")
    for who, d in (("monya1", "monya1_files"), ("abulrob", "abulrob_files")):
        for f in sorted(glob.glob(N + d + "/*_oof.npy")): F[f"{who}:" + os.path.basename(f)[:-8].replace("linear", "lr_linear")] = (f, f.replace("_oof", "_test"))
    return F
