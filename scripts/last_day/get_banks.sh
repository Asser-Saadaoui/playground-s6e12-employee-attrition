#!/bin/bash
# finish the two bank downloads, resuming what is there; at most 4 files at a time
cd "$(dirname "$0")/../bank_new"; P=~/.local/share/uv/tools/kaggle/bin/python; A=areebbb/s6e12-screened-ga2m-token-realmlp-oof; K=superduperspacezebra/s6e12-k32-fixed-order-gentf-oof
( for k in ga2m_k5 ga2m_k15 ga2m_k40 gam_c0.1 gamboost_l4 realmlp_raw realmlp_tok xgb_te_d3 xgb_te_d3_pairte1 lgb_te_l3_pairte1 lgb_te_l3_pairte6; do for s in oof test; do f=areebbb/${s}_$k.npy; [ -s $f ] && [ ! -e $f.pieces ] || echo "$A areebbb ${s}_$k.npy"; done; done
  for k in causal_hr dec_first rev_csv causal_hr_wllr dec_first_wllr rev_csv_wllr; do for s in oof test; do f=k32fix/fix_${k}_$s.npy; [ -s $f ] && [ ! -e $f.pieces ] || echo "$K k32fix fix_${k}_$s.npy"; done; done ) | xargs -P 4 -L 1 sh -c "$P ../last_day/fast_dataset.py \$0 \$1 \$2 4 || $P ../last_day/fast_dataset.py \$0 \$1 \$2 4"
echo finished; ls areebbb/*.pieces k32fix/*.pieces 2>/dev/null
