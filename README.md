# Playground S6E12: employee attrition

**24th of 3,524 teams** in the Kaggle competition [Playground Series S6E12](https://www.kaggle.com/competitions/playground-series-s6e12), December 2026.

The task: predict whether an employee leaves the company (`Yes` / `No`) from 27 columns. This repository has the notebooks, the tests behind the choices, the 21 submitted files and their scores.

| | Private score (ROC AUC) | Place |
|---|---:|---:|
| First place | 0.83952 | 1 |
| **Our final, file 18** | **0.83908** | **24** |
| Our stack without the two public stacks, file 17 | 0.83900 | about 65 |
| Only our own models, file 08 | 0.83858 | about 946 |

The final is 30 % our own stack and 70 % two public stacks by [anshumansingh001](https://www.kaggle.com/anshumansingh001). Many models inside our stack are public too: see [Credits](#credits).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/score_path_dark.png">
  <img src="figures/score_path_light.png" alt="Private score of files 01 to 18, from 0.83752 to 0.83908">
</picture>

**Contents:** [The problem](#the-problem) · [The solution](#the-solution) · [What we learned](#what-we-learned) · [All scores](#all-scores) · [Notebooks](#notebooks) · [Folders](#folders) · [Run it](#run-it) · [Credits](#credits)

## The problem

| | |
|---|---|
| Train | 699,689 rows, 17.8 % `Yes` |
| Test | 299,867 rows |
| Columns | 20 numeric, 7 others, no missing values |
| Origin | generated from a public HR table of 5,000 rows |
| Metric | ROC AUC |

**Who leaves?** Single columns already tell a lot. In the tenth of employees with the lowest engagement 52 % leave, in the tenth with the highest 1.6 %. The lines go up or down almost without turning, so even simple models do well: a logistic regression with one weight per value has a CV of 0.8347, boosted trees 0.8363.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/drivers_dark.png">
  <img src="figures/drivers_light.png" alt="Share of leavers along engagement, burnout, manager support, work-life balance, overtime and salary raise">
</picture>

**What the metric means.** Take one employee who left and one who stayed. The AUC is the chance that the model gives the higher risk to the one who left: 84 times out of 100 here. Only the order of the predictions counts. In the 5 % of employees with the highest predicted risk 71 % leave, in the 5 % with the lowest 0.4 %.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/groups_dark.png">
  <img src="figures/groups_light.png" alt="Share of leavers in 20 groups ordered by predicted risk, from 0.4 to 71.3 percent">
</picture>

**Why tiny steps matter.** Our final and the first place are 0.00044 apart, so gains are given in units of 0.00001 AUC. To see them, all models are compared on the same five folds, `StratifiedKFold(5, shuffle=True, random_state=42)`, the split of most public prediction files. A model cannot tell train rows from test rows (AUC 0.503), so cross-validation (CV) is the guide.

## The solution

```mermaid
flowchart TD
    A["Our simple models<br/>points, stumps, trees"] --> D
    B["Public prediction files<br/>139 models"] --> C{{"Made on our 5 folds?"}}
    C -- "no: 20" --> X["left out"]
    C -- "yes: 119" --> D["Log-odds of every model<br/>two tables, 67 and 127 columns"]
    E["Our readers: 19 GPT-2,<br/>1 DistilGPT-2, 28 small networks"] --> D
    F["Two public networks<br/>that start from a GAM"] --> D
    D --> G["Logistic regression, one penalty per family<br/>mean of the two tables"]
    G --> H["File 17<br/>private 0.83900"]
    H -- "30 %" --> I["File 18, the final<br/>private 0.83908"]
    P["Two public stacks"] -- "70 %" --> I
```

### 1. Many models, one simple stacker

Every model gives one column of log-odds, and one logistic regression with an L2 penalty adds them up. Its weights are learned on four folds and scored on the fifth.

The 46 tree models are nearly copies of each other, a GPT-2 reader is not. So every family of models (trees, GPT-2 readers, networks, linear models) has its own penalty, chosen inside the training folds. Two stacks are averaged: one with a selection of the models, 67 columns, and one with all of them, 127 columns.

### 2. GPT-2 reads each employee as a sentence

A row becomes a text with the label in front:

```text
attrition= Yes age= 35 job_level= 3 monthly_income= 6270 stock_option_level= 0 ...
```

GPT-2 learns to write such sentences. A new employee is then written twice, once with `Yes` and once with `No`, and the score is log P(row \| Yes) − log P(row \| No). This score is a sum over the columns, so we can see what each value says. For this employee burnout, engagement and income speak for leaving, no commute and remote work for staying:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/employee_dark.png">
  <img src="figures/employee_light.png" alt="Evidence of every column for one employee, the sum is +0.52">
</picture>

Every reader sees the columns in its own fixed order and makes its own mistakes, so the mean of many is better. One reader has a CV of 0.8367 to 0.8371, the mean of 19 has 0.83765, better than any other model we trained. Then the curve is flat: 51 readers reach 0.83767. They ran on a Kaggle TPU.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/readers_dark.png">
  <img src="figures/readers_light.png" alt="CV of the mean of k networks: GPT-2 readers flatten near 0.83767, small networks near 0.83747">
</picture>

### 3. Public files are checked before they go in

A public file only helps if its train predictions come from models that did not see the answers. A file made on 10 folds has already seen half of the labels of each of our 5 folds, so it looks too good in our CV.

Such a file gives itself away. Inside one of our folds its predictions come from two different models, and there is a jump between the two halves. 20 public files failed this check:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fold_check_dark.png">
  <img src="figures/fold_check_light.png" alt="Jump of the kept files at most 21, of the 20 files left out 47 to 3555">
</picture>

## What we learned

### A clean CV is a good guide

Over the 17 files with a CV that were sent before the deadline, the rank correlation between CV and private score is 0.64. Three of them had a flawed CV, from files made on 10 folds or from a label leak. File 05 had our best CV when it was sent, and its private score is lower than that of file 03. Without these three the correlation is 0.99.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/cv_private_dark.png">
  <img src="figures/cv_private_light.png" alt="CV against private score of the submitted files">
</picture>

### The public score can be fitted

The public score uses only a part of the test rows, and with enough submissions a ranking can be fitted to it. We tried it once, as an experiment and never as a final: file 19 had our best public score, 0.84639, and our worst private one, 0.83257.

333 other teams had a public score above 0.8405, and 327 of them finished below us. A team's private score comes from the files it chose as finals, so a dot on the upper right can be a fitted public score with an honest final next to it. Ours is one of them.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/teams_dark.png">
  <img src="figures/teams_light.png" alt="Public against private score of 3,513 teams, with our files 18 and 19">
</picture>

### A new kind of model helps, more copies do not

The first GPT-2 reader gave +4.0, a second one with the same recipe +1.8. Another 60 public models of known kinds gave nothing. With 32 more GPT-2 readers (files 20 and 21) both private scores stayed the same.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/gains_dark.png">
  <img src="figures/gains_light.png" alt="Gain in CV of twelve steps, from +11.7 to -3">
</picture>

<details>
<summary>The same numbers as a table</summary>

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

</details>

## All scores

<details>
<summary>CV, public and private score of the 21 files</summary>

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

</details>

\* too high: models made on 10 folds or a label leak inside. Files 17 and 18 were the two finals. Files 20 and 21 were sent on 1 January, after the deadline, and don't count for the ranking. Dates, sources and the full file names are in [`scores.csv`](scores.csv).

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
| `figures/` | the figures of this page and `numbers.json`, the numbers behind them |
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

The figures of this page need no download: `python scripts/figures/draw.py`.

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
