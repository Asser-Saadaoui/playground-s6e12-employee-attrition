#!/bin/bash
# Downloads what the notebooks in this folder read into data/, about 1.7 GB. Stopped halfway? Start it again, finished parts are skipped.
# Needs the Kaggle command line (pip install kaggle) with a login, and the competition joined on the website.
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p data; cd data

step() { [ -e "$1/.done" ] && return 1; echo "== $1"; mkdir -p "$1"; }

# the competition
if step playground-series-s6e12; then
    kaggle competitions download playground-series-s6e12 -p playground-series-s6e12
    unzip -oq playground-series-s6e12/playground-series-s6e12.zip -d playground-series-s6e12
    rm playground-series-s6e12/playground-series-s6e12.zip; touch playground-series-s6e12/.done
fi

# public predictions, whole datasets
for d in georgymamarin/s6e12-oof-test-predictions-16-models-one-split dimitriostsiakoulias/s6e12-attrition-oof-test-predictions \
         vedant26s/s6e12-gpt2-fixed-order-oof next2060/s6e12-oof-judge next2060/s6e12-next2060-oof sametsssx/s6e12-oof-bank-glmboost-token-te \
         superduperspacezebra/s6e12-giraffe-pure-oof-bank jinusun/s6e12-generative-field-token-oof goodpjw2008/s6e12-attrition-series-artifacts \
         fujunhao919/s6e12-five-rank-fits; do
    if step "${d#*/}"; then kaggle datasets download "$d" -p "${d#*/}" --unzip; touch "${d#*/}/.done"; fi
done

# one file of a dataset: file owner/dataset[/version] name folder
file() {
    kaggle datasets download "$1" -f "$2" -p "$3" -q
    if [ -e "$3/$2.zip" ]; then unzip -oq "$3/$2.zip" -d "$(dirname "$3/$2")"; rm "$3/$2.zip"; fi
}

# notebooks 06 and 08: two networks and two stacks by anshumansingh001
d=s6e12-endgame-r383-r385
if step $d; then
    for k in tabm_k16 plr_swiglu_resmlp; do for s in oof test; do file anshumansingh001/$d "r383/383_clean_gam_offset_${k}_3s_$s.npy" $d; done; done
    touch $d/.done
fi
d=s6e12-endgame-final-375v2-and-380
if step $d; then
    for k in 16u 22u; do for s in oof test; do file anshumansingh001/$d "375v2_$k/375v2_Track_${k}_Arm1_Anchor_Plus_361v3_BlendMT_$s.npy" $d; done; done
    touch $d/.done
fi

# notebook 05: three public stacks, outputs of public notebooks
stack() { if step "${1#*/}"; then kaggle kernels output "$1" -p "${1#*/}" --file-pattern "$2"; touch "${1#*/}/.done"; fi; }
stack dhananjayk2609/s6e12-who-leaves-staircase-honest-stack stack_test
stack firefox0331/s6e12-nested-cv-stack-picked-by-cv submission
stack next2060/s6e12-adding-public-oofs-which-gains-are-real submission

# notebook 07: three versions of one public file, and our own files unpacked
d=s6e12-dec23-best-posterior-checkpoint
if step $d; then
    for v in 12 14 16; do file sameershaikh27/$d/$v best_dec29_submission.csv $d; mv $d/best_dec29_submission.csv $d/v$v.csv; done
    touch $d/.done
fi
mkdir -p s6e12-our-files/submissions
for f in ../../submissions/*.csv.gz; do gunzip -c "$f" > "s6e12-our-files/submissions/$(basename "$f" .gz)"; done
echo "ready"
