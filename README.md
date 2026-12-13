# COSC329-Project

Project on Student Failing AI implementation and analysis

## Setup

The project uses docker to setup by hand. This way the model can be run from start to finish.

### 1. Clone the repo

Open up a terminal of your choosing and run the command

```bash
git clone https://github.com/TheUQGuy/COSC-329-Final-Project.git
```

from the folder you wish to clone the project to.

### 2.Docker

#### Install Docker

Docker helps containerize the application. Although there may only be a single image being run, it allows for consistency across machines which is why I chose it.

You can install docker [here](https://docs.docker.com/desktop/)

Pick your operating system and install it from there.

#### Run docker

From a terminal go to the folder with the `docker-compose.yml` file. Once there run the command

```bash
docker compose build
```

Which will build the container.

### 3. Download the dataset

The dataset is not originally in the repo due to size constraints. Therefore you need to install it using the docker script:

```bash
docker compose run --rm pipeline python scripts/download_oulad.py
```

This puts the seven OULAD CSVs into data/raw/:

```
assessments.csv  courses.csv  studentAssessment.csv  studentInfo.csv
studentRegistration.csv  studentVle.csv  vle.csv
```

This script tries Kaggle first (the more reliable option) and then the UCI.

If Kaggle asks for credentials:

- create an API token at https://www.kaggle.com/settings (API → Create New Token)
- Put KAGGLE_USERNAME and KAGGLE_KEY in a .env file

### 4. Preprocess the Data

Run the command

```bash
docker compose run --rm pipeline python src/data_prep/preprocess.py
```

This transforms the combined csvs into the 2 datasets:

| File                             | Who is in it                                                              |
| -------------------------------- | ------------------------------------------------------------------------- |
| `features_drop.parquet` / `.csv` | Students still enrolled at the cut-off                                    |
| `features_keep.parquet` / `.csv` | Everyone, including students who withdrew before the cut-off (as at-risk) |

This was done for comparisons sakes as the results are quite interesting.

### 5. Run the models

The full protocol: 10-fold cross-validations repeated over 25 trials with shuffles. SMOTE is done on the training folds with precision recall, F1 and ROC-AUC are recorded.

Buckle up. It is a looooooooooong process unfortunately.

```bash
docker compose run --rm pipeline python scripts/run_all.py
```

Runs all of the models at once. To run them individually you are able to do so to save time and run only one at a time.

```bash
docker compose run --rm pipeline python src/models/logistic_regression.py   # -> results/logreg_*
docker compose run --rm pipeline python src/models/random_forest.py         # -> results/rf_*
docker compose run --rm pipeline python src/models/xgboost_model.py         # -> results/xgb_*
docker compose run --rm pipeline python src/models/svm.py                   # -> results/svm_* (slowest)
docker compose run --rm pipeline python src/models/naive_bayes.py           # -> results/nb_*
```

Each model's hyperparameters are at the top of its script. Each model also follows a standardized pipeline that is in the src/pipeline folder with pipeline settings in the config.py folder.

### 6. Results and figures

Everything is written to `results/` (which is git-ignored, since it's generated).

Per model and table, in `results/`:

| File                                                                                                                              | What it has                                              |
| --------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| `<model>_<mode>_summary.csv`                                                                                                      | Mean and SD of precision, recall, F1 and ROC-AUC         |
| `<model>_<mode>_folds.csv`                                                                                                        | The score of every one of the 250 test folds             |
| `<model>_<mode>_config.json`                                                                                                      | The settings that run used                               |
| `<model>_<mode>_oof.csv`                                                                                                          | Each student's out-of-fold score (for ROC and PR curves) |
| `logreg_*_coefficients.csv`, `rf/xgb_*_importances.csv`, `*_permutation.csv`, `nb_*_class_means.csv`, `svm_*_support_vectors.csv` | What each model learned                                  |
| `run_log.csv`                                                                                                                     | When each model finished and how long it took            |

`<model>` is one of `nb`, `logreg`, `xgb`, `rf`, `svm`, and `<mode>` is `drop` or `keep`.

Figures and tables go to `results/figures/`:

| File                              | Shows                                                                |
| --------------------------------- | -------------------------------------------------------------------- |
| `summary_table.md` / `.csv`       | Mean ± SD of all four metrics for every model and table              |
| `model_comparison.csv`            | Paired fold-by-fold ROC-AUC differences between every pair of models |
| `metrics_<mode>.png`              | The four metrics per model, error bars = 1 SD                        |
| `folds_<mode>.png`                | Spread of the 250 fold scores per model                              |
| `trials_<mode>.png`               | ROC-AUC of each of the 25 trials                                     |
| `drop_vs_keep.png`                | ROC-AUC and recall on the two tables side by side                    |
| `roc_<mode>.png`, `pr_<mode>.png` | ROC and precision-recall curves                                      |
| `features_<mode>.png`             | Top features per model                                               |
| `scores_<mode>.png`               | Heatmap of mean ± SD per model and metric                            |
| `fold_heatmap_<mode>.png`         | ROC-AUC of every fold per model                                      |
| `winshare_<mode>.png`             | How often each model beats each other model                          |
| `confusion_<mode>.png`            | Confusion matrix per model                                           |
| `correlations_<mode>.png`         | Correlation between the numeric features                             |

`summary_table.md` is the place to start: it has the headline numbers for every model.

### 7. Run the tests

```bash
docker compose run --rm pipeline pytest
```

This runs every unit test in `tests/` and prints each test's name. The tests use small fake
data, so they don't need the dataset downloaded. To run just one part:

```bash
docker compose run --rm pipeline pytest tests/models
```

`tests/` mirrors `src/`: every `src/<folder>/<name>.py` has a matching
`tests/<folder>/test_<name>.py`.

### Optional: shell or Jupyter

I originally had jupyter in mind for outputting the images in an easy fashion but the results folder is sufficient in my opinion. It can still very much be used, if you so desire.

```bash
docker compose run --rm pipeline bash   # a shell inside the container
docker compose up jupyter               # then open http://127.0.0.1:8888
```

Jupyter needs `JUPYTER_TOKEN` set in `.env` (generate one with
`python -c "import secrets; print(secrets.token_hex(24))"`) and refuses to start without it.
It's only for the demo, not part of the pipeline.

## Full run, start to finish

```bash
git clone https://github.com/TheUQGuy/COSC-329-Final-Project.git
cd COSC-329-Final-Project
docker compose build
docker compose run --rm pipeline python scripts/download_oulad.py
docker compose run --rm pipeline python src/data_prep/preprocess.py
docker compose run --rm pipeline python scripts/run_all.py
docker compose run --rm pipeline pytest
```

## Project structure

```folder
src/
  data_prep/       raw OULAD CSVs -> feature tables (run once, before modelling)
  pipeline/        shared modelling code: config, loading, preprocessing, SMOTE, CV, reporting
  models/          one script per classifier
  visualization/   result tables and figures
scripts/           download_oulad.py, run_all.py
tests/             mirrors src/ and scripts/
data/raw/          downloaded OULAD CSVs (git-ignored)
data/processed/    feature tables (git-ignored)
results/           model outputs and figures (git-ignored)
```

The pipeline is refitted inside every fold, so imputation, scaling and SMOTE only ever learn
from the training folds, and each test fold is scored on real students only.
