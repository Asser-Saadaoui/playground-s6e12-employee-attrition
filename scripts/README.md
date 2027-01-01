# Scripts

The tests behind the choices, kept as they ran. Only the paths were changed: every script now looks for its files in this folder.

| Path | Content |
|---|---|
| `build01.py`, `build02.py`, `build03.py` | write the notebooks `baselines`, `first_stack` and `gpt2_one_fold` |
| `make02.py`, `stack.py` | file 02 and the first stacking tests |
| `st/` | stacking: files 04 to 14, checks of the public files, tests of every idea |
| `seq/` | the networks in JAX: GPT-2, small transformers, fill-in transformer. `build*.py` write the Kaggle notebooks, `chk_*.py` compare the code with PyTorch and test it on a few rows |
| `gpt2b/` | writes the DistilGPT-2 notebook (03) |
| `gen/` | how the data was generated |
| `nll/` | a small network that never sees a label, trained on the laptop |
| `final/` | writes notebooks 01 and 02 |
| `last_day/` | 31 December: `t*` penalties and blends (files 15 and 16), `u*` checks of the public networks and stacks (files 17 and 18), `v*` the file fitted to the leaderboard (19), `build_nb*.py` write notebooks 05 to 07 |
| `late/` | 1 January, after the deadline: files 17 and 18 again with 51 GPT-2 readers (files 20 and 21), `build_nb08.py` writes notebook 08 |
| `shakeup/` | how many places teams lost between public and private in six earlier competitions |
| `figures/` | the figures of the main README: `measure.py` takes the numbers from the working folder, `draw.py` draws them and needs only the repository |
| `attach_log.py` | puts the log of a Kaggle run back under the cells of its notebook |
| `*/kernel-metadata.json` | settings of the Kaggle runs: GPU or TPU, input datasets |

## The most useful ones

| Script | What it does |
|---|---|
| `st/fast.py` | the fast stacker that the others import |
| `st/gate.py` | tests a new model on top of the stack. The rule: at least +0.00001 AUC, and better in 4 of 5 folds |
| `st/tenall.py` | finds public files that were made on 10 folds |
| `last_day/u4_labels.py` | finds files that have seen labels of the scored fold |
| `last_day/t7_nested.py` | one penalty per family of models, chosen inside the training folds |
| `st/risky.py` | what a file fitted to the public leaderboard would score on private |
| `last_day/v1_lib.py` | the public score of a ranking without knowing the answers |

## To run them again

They used one working folder of 8.7 GB, which is not in the repository. Put these folders here first:

| Folder | Content |
|---|---|
| `data/` | the competition files |
| `original/` | the [5,000 original rows](https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026) |
| `bank/`, `bank_new/` | the public prediction files |
| `oof/`, `subs/` | the predictions and the submission files |

Run each script from its own folder, for example `cd st && python gate.py own`. Many of them read files that an earlier script saved.

The notebook builders need no data. They write the same code as in the notebooks of this repository, with two exceptions: `build08.py` was extended after `fill_in_transformer` had been sent, and `gpt2_sentences_tpu` starts at column order 50 instead of 0.
