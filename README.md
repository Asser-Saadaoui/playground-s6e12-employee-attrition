# Playground S6E12: employee attrition

Kaggle competition [Playground Series S6E12](https://www.kaggle.com/competitions/playground-series-s6e12), December 2026: predict whether an employee leaves the company (`Yes` / `No`) from 27 columns. Metric: ROC AUC, so only the order of the predictions counts.

**Result: 24th of 3,524 teams**, private score 0.83908. First place: 0.83952.

The final file is 30 % our own stack and 70 % two public stacks by [anshumansingh001](https://www.kaggle.com/anshumansingh001). Our stack alone scored 0.83900, about place 65. Many models inside it are public too: see [Credits](#credits). The best file with only our own models scored 0.83858, about place 946.

## Data

699,689 train rows (17.8 % `Yes`) and 299,867 test rows, 20 numeric columns and 7 others, no missing values. The rows were generated from a public HR table of 5,000 rows. A model cannot tell train from test (AUC 0.503), so cross-validation is the guide: `StratifiedKFold(5, shuffle=True, random_state=42)`, the same split as the public prediction files.

## Main ideas

1. **Many models, one simple stacker.** The log-odds of all models go into one logistic regression with an L2 penalty. Two stacks are averaged, with 67 and 127 prediction columns. Every family of models (trees, GPT-2 readers, networks, linear models) has its own penalty, chosen inside the training folds.
2. **GPT-2 reads each employee as a sentence.** The label comes first, then the columns in one fixed order. A new row is scored by log P(row \| Yes) − log P(row \| No). Each column order makes different mistakes: one reader has a CV of 0.8367 to 0.8371, the mean of 19 has 0.83765, better than any other model we trained. They ran on a Kaggle TPU.
3. **Public files are checked before they go in.** A file made on 10 folds has already seen half of the labels of each of our 5 folds, so it looks too good in CV. Inside one of our folds its predictions come from two different models, and the jump between the two halves gives it away. 20 public files failed this check.

## Scores

| File | What is inside | CV | Public | Private |
|---|---|---:|---:|---:|
| 01 | points model, stumps and trees, stacked | 0.83633 | 0.83778 | 0.83752 |
| 02 | 16 public models + our three | 0.83742 | 0.83861 | 0.83856 |
| 03 | + 26 public models + a public GPT-2 reader | 0.83771 | 0.83886 | 0.83881 |
| 04 | + 54 more public models | 0.83786 * | 0.83881 | 0.83878 |
| 05 | + 39 public evidence columns | 0.83804 * | 0.83879 | 0.83875 |
| 06 | only models that read the data directly | 0.83784 * | 0.83885 | 0.83882 |
| 07 | mean of 4 own small networks, no stack | 0.83714 | 0.83844 | 0.83846 |
| 08 | stack of our own five models | 0.83739 | 0.83852 | 0.83858 |
| 09 | 06 without its 12 files made on 10 folds | 0.83776 | 0.83888 | 0.83885 |
| 10 | all 122 models on the same 5 folds, none chosen by its score | 0.83776 | 0.83887 | 0.83886 |
| 11 | 09 + our DistilGPT-2 reader | 0.83778 | 0.83890 | 0.83887 |
| 12 | 10 + our DistilGPT-2 reader | 0.83777 | 0.83888 | 0.83888 |
| 13 | 11 + means of 19 own GPT-2 readers and 28 small networks | 0.83783 | 0.83897 | 0.83895 |
| 14 | 12 + the same two means | 0.83780 | 0.83893 | 0.83893 |
| 15 | 13 and 14 again with one penalty per family, mean of the two | 0.83784 | 0.83899 | 0.83896 |
| 16 | 60 % file 15 + 40 % three public stacks | | 0.83898 | 0.83896 |
| 17 | 15 + two public networks that start from a GAM | 0.83789 | 0.83903 | 0.83900 |
| **18** | **30 % file 17 + 70 % two public stacks, the final** | **0.83800** | **0.83920** | **0.83908** |
| 19 | fitted to the public leaderboard, an experiment | | 0.84639 | 0.83257 |
| 20 | 17 with 51 GPT-2 readers instead of 19, late | 0.83789 | 0.83905 | 0.83900 |
| 21 | 18 with the same 51 readers, late | 0.83800 | 0.83921 | 0.83908 |

\* too high: models made on 10 folds or a label leak inside. Files 17 and 18 were the two finals. Files 20 and 21 were sent on 1 January, after the deadline, and don't count for the ranking. Dates, sources and the full file names are in [`scores.csv`](scores.csv).

## What we learned

![CV and private score of the submitted files](cv_and_private.png)

- **A clean CV is a good guide.** Over the 17 files with a CV that were sent before the deadline, the rank correlation between CV and private score is 0.64. Without the three files with a flawed CV it is 0.99.
- **The public score can be fitted.** File 19 had our best public score and our worst private one. 333 other teams had a public score above 0.8405, and 327 of them finished below us.
- **A new kind of model helps, more copies do not.** With 32 more GPT-2 readers (files 20 and 21) both private scores stayed the same. Gains in the stack, in units of 0.00001 AUC:

| Step | Gain in CV |
|---|---:|
| first public GPT-2 reader | +4.0 |
| a second one with the same recipe | +1.8 |
| our DistilGPT-2 reader, columns in reversed order | +1.4 |
| mean of 19 own GPT-2 readers | +4.1 |
| mean of 51 own GPT-2 readers instead of 19 | +0.3 |
| one penalty per family of models | +1.4 |
| two public networks that start from a GAM | +4.8 |
| mix with two public stacks | +11.7 |
| trees that see how surprising each value is | 0.0 |
| a transformer that first learns to fill in hidden values | +0.2 |
| 60 more public models of known kinds | −0.8 |
| a stacker trained with a ranking loss | −3 |

## Notebooks

In [`notebooks/`](notebooks/), with their outputs:

| Notebook | Makes | Ran on |
|---|---|---|
| `01_final_62_models` | file 09 | laptop, 3 min |
| `02_final_122_models` | file 10 | laptop, 4 min |
| `03_gpt2_reader` | the DistilGPT-2 reader of files 11 and 12 | Kaggle, T4 x2, 10.7 h |
| `04_nineteen_gpt2_readers_tpu` | 19 GPT-2 readers and 28 small networks, for files 13 and 14 | Kaggle, TPU, 8 h |
| `05_family_penalties_and_blend` | files 15 and 16 | laptop, 4 min |
| **`06_two_networks_and_public_stacks`** | **files 17 and 18, the competition result** | laptop, 4 min |
| `07_fitted_to_the_public_leaderboard` | file 19 | laptop, 2 min |
| `08_fifty_one_gpt2_readers` | files 20 and 21, sent after the deadline | laptop, 4 min |

In [`experiments/`](experiments/):

| Notebook | Content |
|---|---|
| `baselines` | points model, stumps, trees: file 01 |
| `first_stack` | file 03 |
| `gpt2_one_fold` | first test of GPT-2 on one fold |
| `small_networks_t4` | small networks that write the row, two T4: file 07 |
| `fill_in_transformer` | a transformer that first learns to fill in hidden values, used in file 08 |
| `surprise_of_every_value` | how surprising each value is for that transformer |
| `gpt2_new_orders_tpu` | 32 more GPT-2 readers with new column orders, mean 0.83766. Finished after the deadline, used in notebook 08 |
| `not_run/` | five notebooks that were prepared but never ran |

## Folders

| Path | Content |
|---|---|
| `notebooks/` | the main notebooks, `get_data.sh`, and in `data/` the predictions of our own networks |
| `experiments/` | the other notebooks |
| `scripts/` | the tests behind the choices, see [`scripts/README.md`](scripts/README.md) |
| `submissions/` | the 21 submitted files, compressed |
| `scores.csv` | CV, public and private score of every file |

The competition data and the prediction files of other people are not in the repository: `get_data.sh` downloads them from Kaggle. Of our GPT-2 readers (19 and 32) and the 28 small networks only the means are stored. So notebooks 05, 06 and 08 print one reader where the saved output shows 19 or 32, and 08 leaves out its chart. The files they write are the same. The single predictions are the outputs of notebook 04 and of `gpt2_new_orders_tpu`.

## Run it

```bash
uv venv --python 3.13
uv pip install -r requirements.txt
source .venv/bin/activate
bash notebooks/get_data.sh        # about 1.7 GB
```

The download needs a Kaggle login, and the competition joined on its page. Then open notebook 01, 02, 05, 06, 07 or 08 with the `.venv` kernel and run all the cells. Each one needs about 5 GB of memory, so run one at a time.

The networks (03, 04 and most experiments) run on Kaggle with a GPU or a TPU. The settings of each run are in the `kernel-metadata.json` files in `scripts/`. The GPT-2 readers also need the [5,000 original rows](https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026) as an input and, on the TPU, [GPT-2](https://www.kaggle.com/datasets/steubk/gpt2-openai).

## Credits

Most of the score comes from files that other people shared. Thank you to their authors!

| Author | Files | Licence |
|---|---|---|
| anshumansingh001 | [two networks](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-r383-r385) (file 17) and [two stacks](https://www.kaggle.com/datasets/anshumansingh001/s6e12-endgame-final-375v2-and-380) (70 % of file 18) | CC0 |
| georgymamarin | [16 models](https://www.kaggle.com/datasets/georgymamarin/s6e12-oof-test-predictions-16-models-one-split) | Apache 2.0 |
| dimitriostsiakoulias | [26 models](https://www.kaggle.com/datasets/dimitriostsiakoulias/s6e12-attrition-oof-test-predictions) | CC0 |
| vedant26s | [GPT-2 reader](https://www.kaggle.com/datasets/vedant26s/s6e12-gpt2-fixed-order-oof), and the recipe of our own readers | CC BY 4.0, recipe Apache 2.0 |
| next2060 | [GPT-2 readers and networks](https://www.kaggle.com/datasets/next2060/s6e12-oof-judge), [GLM-boost, TabM, RealMLP](https://www.kaggle.com/datasets/next2060/s6e12-next2060-oof) | Apache 2.0, CC0 |
| yekenot | [RealMLP](https://www.kaggle.com/code/yekenot/ps-s6-e12-realmlp-pytabkit) | Apache 2.0 |
| sametsssx | [GAM, GLM-boost, boosting, RealMLP](https://www.kaggle.com/datasets/sametsssx/s6e12-oof-bank-glmboost-token-te) | CC0 |
| superduperspacezebra | [networks that read the row column by column](https://www.kaggle.com/datasets/superduperspacezebra/s6e12-giraffe-pure-oof-bank) | CC0 |
| jinusun | [field transformers](https://www.kaggle.com/datasets/jinusun/s6e12-generative-field-token-oof), and the idea of our small networks | CC0 |
| goodpjw2008 | [boosting, RealMLP, field transformers](https://www.kaggle.com/datasets/goodpjw2008/s6e12-attrition-series-artifacts) | CC0 |
| dhananjayk2609, firefox0331, next2060 | the three stacks of file 16: [1](https://www.kaggle.com/code/dhananjayk2609/s6e12-who-leaves-staircase-honest-stack), [2](https://www.kaggle.com/code/firefox0331/s6e12-nested-cv-stack-picked-by-cv), [3](https://www.kaggle.com/code/next2060/s6e12-adding-public-oofs-which-gains-are-real) | public notebooks |
| sameershaikh27, fujunhao919, akibshaikh07, angjustinl, actuallyhrishi, omralinovtllama, megayak | the public rankings and ideas behind file 19, linked in notebook 07 | CC0, CC BY 4.0 |

GPT-2 with the label first comes from Chris Deotte's winning solution of [S6E10](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/1st-place-tfms-and-llms-with-tabular-data), fixed column orders from Takehiro Yasuda, and the fill-in transformer from Fritz Cremer and Altan Sener. Masaya Kawamata, Subodh Dahal and URAD shared other ideas used here.
