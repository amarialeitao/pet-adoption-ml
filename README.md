<div align="center">

# Learning about Pet Adoption

**Can a pet's listing tell us whether it will be adopted, and how fast?**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Status](https://img.shields.io/badge/status-final%20notebook-blue)](#roadmap)
[![Conventional Commits](https://img.shields.io/badge/Conventional%20Commits-1.0.0-fe5196?logo=conventionalcommits&logoColor=white)](https://www.conventionalcommits.org/)

Machine Learning course project · *Aprendizagem Automática 2026/27* · Faculdade de Ciências, Universidade de Lisboa

</div>

## At a glance

| | |
|---|---|
| Problem | About 15,000 pet listings from [PetFinder.my](https://www.petfinder.my/), a Malaysian animal welfare platform. We ask whether a listing's attributes predict if the pet is adopted and how quickly. |
| Task 1 (supervised) | Binary classification (adopted or not), multiclass classification (adoption speed, 5 and 3 classes), and separate cat and dog models. |
| Task 2 (unsupervised) | Clustering adopted pets to look for groups with similar adoption speed, and our own question: are there types of rescuers, and do they differ in adoption outcomes? |
| Stack | Python, pandas, NumPy, scikit-learn, SciPy, Matplotlib, Seaborn, Jupyter |
| Evaluation | Nested cross-validation grouped by rescuer, macro-F1 as the main metric, every model compared with baselines |
| Deadline | 20 December 2026 |

Status: all experiments for Tasks 1 and 2 are done and documented in `notebooks/04` to `notebooks/08`, with the critical discussion in [`reports/FINAL_DISCUSSION.md`](reports/FINAL_DISCUSSION.md). We are now merging this work into the official notebook and preparing the submission.

## Main results

All numbers below come from the executed notebooks. Task 1 scores are from nested cross-validation grouped by `RescuerID` (5 outer folds, seed 42), so every model is tested on rescuers it never saw during training. "±" is the standard deviation over the outer folds.

### Task 1: supervised learning

| Target | Majority baseline | Best models (macro-F1) | Secondary metric | Chosen classifier |
|---|---|---|---|---|
| `ADOPTION` (2 classes) | 0.419 | SVM 0.669 ± 0.008, bagging 0.667 ± 0.012, logistic regression 0.665 ± 0.012 | ROC-AUC: SVM 0.773, LR 0.762, bagging 0.763 | Logistic regression (D-023) |
| `AdoptionSpeed3` (3 classes) | 0.218 | LR 0.496 ± 0.017, SVM 0.496 ± 0.018 | QWK: SVM 0.347, LR 0.318 | RBF SVM (D-027) |
| `AdoptionSpeed` (5 classes) | 0.087 | SVM 0.298, LR 0.292, Naive Bayes 0.289 | QWK: SVM 0.295, LR 0.265 | RBF SVM (D-027) |

What we found:

- Adoption can be predicted, but only moderately. The best models reach macro-F1 of about 0.67, balanced accuracy of about 0.70 and ROC-AUC of about 0.77. Precision for "not adopted" stays near 0.47 at a recall of about 0.70, so a model like this could help a shelter rank listings that need attention. It could not decide alone which pet will be adopted.
- Adoption speed is much harder. Same-day adoption (2.7% of listings) is practically unpredictable, and nothing in a listing separates "adopted in week 2" from "adopted in month 2". Still, 60 to 71% of the 5-class predictions are correct or off by one class.
- Three speed classes work better than five. A model trained on {fast, medium, not adopted} matches the 5-class model on macro-F1 and does better on QWK (SVM 0.347 vs 0.319).
- Separate cat and dog models do not beat the joint model overall (differences of 0.004 macro-F1 or less). For the speed targets they help cats (SVM, 3 classes: 0.430 to 0.470) and slightly hurt dogs (0.525 to 0.510). The joint model treats "cat" as a strong signal for "fast".
- We chose logistic regression for `ADOPTION` because the three best models are tied and it is the simplest: lowest train/test gap, interpretable coefficients and a run time 4 to 5 times shorter than the SVM. For the speed targets the SVM has a consistently higher QWK (4 of 5 folds with 3 classes, 5 of 5 with 5 classes), which means smaller mistakes on an ordered target, so we chose it there.
- Handling class imbalance mattered more than the algorithm. Class weights roughly doubled the recall of "not adopted" (logistic regression: 0.32 to 0.69) without changing ROC-AUC. Accuracy would have picked the wrong model: k-NN has the highest accuracy (0.709) and the lowest macro-F1 (0.589).
- Splitting by rescuer matters. Random splits overestimate ROC-AUC by about 0.03 to 0.04 for a decision tree and k-NN.
- Without the `RescuerCount` feature, macro-F1 drops by 0.01 to 0.03 and bagging becomes the best `ADOPTION` model (0.663 vs 0.648 for logistic regression). The team kept logistic regression as the main model and reports this as a sensitivity check.

### Task 2: unsupervised learning

| | Task 2.1: adopted pets | Task 2.2: rescuers (our own question) |
|---|---|---|
| Units | 10,790 adopted pets, 17 features | 1,003 rescuers with at least 3 listings (9,586 listings), 13 profile features |
| Method | k-means, k = 3 (silhouette peak); Ward linkage agrees (ARI 0.62) | k-means, k = 3 (silhouette and Davies-Bouldin); stable across starts (ARI ≥ 0.95) |
| Silhouette | 0.20 | 0.24 |
| Clusters | Declared care "not sure"; vaccinated and dewormed; young and not vaccinated (60% cats) | Cat rescuers with little declared care; dog rescuers with little declared care; mixed-species rescuers with full declared care and older pets |
| Link with adoption | NMI ≤ 0.015 for every method and k; above chance but no larger than a single feature | η² of 2 to 4% for all rescuers; 13 to 25% for the 200 rescuers with 10 or more listings |

What we found:

- Adopted pets do not form groups with different adoption speeds. The structure is weak (silhouette below 0.25), and the three clusters, which split on declared veterinary care, species and age, all contain almost the same mix of speeds.
- Rescuers fall into three types by species and declared care, not by size or by how they present their listings. Over all 1,003 rescuers, cat rescuers have the best outcomes (80% of listings adopted, 33% in the first week, averaged per rescuer) and full-care rescuers the worst (70%, 21%). The gap is wider among the 200 rescuers with 10 or more listings: 92% adopted and 38% in the first week for cat rescuers, against 75 to 77% and 16 to 19% for the other two types.
- Most of that gap comes from which pets are listed. Within the same species and age band, listings from full-care rescuers are adopted as often as the others, except for adult animals.

Across both tasks, the signal is mostly in "adopted or not" and much weaker in "how fast". The same factors keep returning: age, species, declared care and the rescuer. The full discussion, including threats to validity and a table separating findings from untested hypotheses, is in [`reports/FINAL_DISCUSSION.md`](reports/FINAL_DISCUSSION.md).

## Tasks

### Task 0: know your data
Exploratory data analysis, a data quality audit and the preprocessing shared by both tasks. After correct parsing, the data had fewer errors than first expected: the remaining issues are breed/species mismatches, repeated breeds, 9 duplicate listings, skewed `Fee` and `Age`, and age heaping. See [`reports/EDA_DIAGNOSTIC.md`](reports/EDA_DIAGNOSTIC.md).

### Task 1: supervised learning
1. Adoption (binary): `ADOPTION` = 1 if the pet was adopted (`AdoptionSpeed` in {0,1,2,3}), 0 otherwise (`AdoptionSpeed` = 4).
2. Adoption speed (multiclass): the original 5 classes, and 3 classes {0-1, 2-3, 4}.
3. Cats vs. dogs: specialised models per species, compared with the joint models.

The assignment asks for 5 classifiers from at least 3 families, cross-validation, per-class analysis with confusion matrices, and a justified choice of the best classifier. We used a decision tree, Gaussian Naive Bayes, k-NN, logistic regression and an RBF SVM, plus bagging of 100 trees as the optional ensemble.

### Task 2: unsupervised learning
1. Cluster adopted pets and check whether the groups share an adoption speed, using internal and external clustering metrics. Adoption speed is never used to build the clusters or to choose k.
2. Our own question: cluster rescuers by how they list their pets, then compare adoption outcomes across the groups.

## Dataset

A modified subset of the Kaggle competition [PetFinder.my Adoption Prediction](https://www.kaggle.com/c/petfinder-adoption-prediction/), supplied by the course instructor.

- 14,993 listings × 24 columns (dogs and cats), plus lookup tables for breeds (307), colours (7) and Malaysian states (15). 14,984 listings remain after removing duplicates.
- Target `AdoptionSpeed`: 0 = same day, 1 = 1 to 7 days, 2 = 8 to 30 days, 3 = 31 to 90 days, 4 = not adopted after 100 days. 72% of listings are adopted and 28% are not.
- Features describe the animal (type, age, breed, gender, colours, size, fur), its declared care (vaccinated, dewormed, sterilised, health), the listing (fee, quantity, photos, videos, description) and the rescuer.

Every column is described in [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md).

> The data files are not included in this repository. They come from a Kaggle competition whose redistribution terms are unclear, and students get them through the course page. See [`data/README.md`](data/README.md) to set them up locally.

## Methodological constraints

This is an academic project, so we only use methods from the course syllabus: decision trees, k-NN, Naive Bayes, linear and regularised models, perceptron, SVMs and kernels, multilayer perceptrons, ensembles (voting, bagging, boosting, stacking), and k-means and hierarchical clustering. Methods that led the original Kaggle leaderboard, such as gradient boosting libraries, image CNNs and external sentiment APIs, were studied for insight and left out. Details are in [`docs/COURSE_SCOPE.md`](docs/COURSE_SCOPE.md).

## Repository structure

```text
pet-adoption-ml/
├── README.md
├── requirements.txt
├── docs/
│   ├── PROJECT_BRIEF.md       assignment summary
│   ├── COURSE_SCOPE.md        syllabus and allowed techniques
│   ├── METHODOLOGY.md         workflow and evaluation protocol
│   ├── DATA_DICTIONARY.md     columns, codes and data issues
│   ├── RESEARCH.md            notes on the Kaggle competition
│   ├── DECISIONS.md           decision log (D-001 to D-036)
│   ├── MEETING_NOTES.md
│   └── assignment/            professor's statement (HTML)
├── data/
│   ├── README.md              how to obtain the data
│   ├── raw/                   original files, never modified (git-ignored)
│   └── processed/             generated files (git-ignored)
├── notebooks/
│   ├── AA_202627_Project.ipynb        official notebook (final deliverable)
│   ├── 01_EDA.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_evaluation_protocol.ipynb
│   ├── 04_task1_1_binary.ipynb
│   ├── 05_task1_2_multiclass.ipynb
│   ├── 06_task1_3_species.ipynb
│   ├── 07_task2_clustering.ipynb
│   └── 08_task2_2_rescuer_profiles.ipynb
├── src/
│   ├── preprocessing/         loader.py, cleaning.py
│   ├── features/              build.py
│   ├── supervised/            evaluation.py, models.py, tuning.py, species.py
│   └── unsupervised/          clustering.py, rescuers.py
├── reports/
│   ├── EDA_DIAGNOSTIC.md
│   ├── FINAL_DISCUSSION.md
│   └── figures/
└── submission/
    └── README.md              how the final ZIP is built
```

## Getting started

```bash
git clone https://github.com/amarialeitao/pet-adoption-ml.git
cd pet-adoption-ml

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# place the course data files in data/raw/ (see data/README.md), then:
jupyter notebook
```

Run the numbered notebooks in order (`01` to `08`). Notebooks `04` and `05` use nested cross-validation and take a while on a laptop. Always load the CSV through `src/preprocessing/loader.py`, because `pandas.read_csv` mis-parses the file (D-007).

## Decisions

The full log, with reasons and status, is in [`docs/DECISIONS.md`](docs/DECISIONS.md), and [`docs/COURSE_SCOPE.md`](docs/COURSE_SCOPE.md#syllabus-check-of-our-decisions) checks each decision against the syllabus. The main accepted decisions are:

| Decision | What we do | Why |
|---|---|---|
| Cleaning before CV, learning inside CV (D-009) | Fixed, target-free cleaning runs once on all data; encoding, grouping and scaling are fitted in a scikit-learn `Pipeline` on the training folds only | Keeps information from the test folds out of training |
| Breed fixes (D-010) | A breed of the wrong species becomes unknown; `Breed2 == Breed1` becomes 0; a lone `Breed2` moves to `Breed1` | Guessing the real breed would invent data, and a repeated breed is not a mix |
| Names (D-011) | Placeholder names ("No Name", "Unknown", "-") count as missing; `Name` is only used through `HasName` | They mean "no name" |
| Duplicates (D-012) | Listings identical except for `PetID` are dropped (14,993 to 14,984 rows) | The same pet could otherwise appear in training and test folds |
| 3-class adoption speed (D-013) | `AdoptionSpeed3` = {0-1 fast, 2-3 medium, 4 not adopted}, next to the original 5 classes | Suggested by the template; same-day adoption is only 2.7% of listings |
| Rare categories (D-014) | Breeds and states with under 1% of the training rows are merged into one "infrequent" category inside the pipeline | 176 breeds, 3 of which cover 72%; learning the grouping per fold avoids leakage |
| `RescuerCount` (D-015) | The number of listings by the same rescuer is a feature; Task 1 is reported with and without it | Strong signal (63% to 83% adoption) that uses no target, but it counts listings that may sit in the test fold |
| Model inputs (D-016) | 23 columns: one-hot nominal, scaled ordinal, `log1p` and scaled skewed numbers, binary flags; IDs and raw text excluded | One pipeline for every classifier keeps the comparison fair |
| Grouped cross-validation (D-017) | 5-fold `StratifiedGroupKFold` by `RescuerID`, seed 42 | Models are tested on rescuers they never saw |
| Metrics (D-018) | Macro-F1 as the main metric; balanced accuracy, recall of "not adopted" and ROC-AUC (binary); quadratic weighted kappa (speed); accuracy for reference only | With 72% adopted, accuracy rewards ignoring the minority class |
| Baselines (D-019) | Majority-class and stratified-random `DummyClassifier` for every target | Every model has to beat "no learning" |
| Imbalance (D-020) | `class_weight="balanced"` where supported; no resampling | Stays within the syllabus and inside the folds |
| Tuning (D-021) | `GridSearchCV` on the same grouped folds; nested CV for the reported scores | Scores from the tuning folds are optimistic |
| Best `ADOPTION` classifier (D-023) | Class-weighted, L2-regularised logistic regression | Tied with the SVM and bagging, with the least overfitting, readable coefficients and a much shorter run time |
| Best speed classifier (D-027) | RBF SVM, for 3 and 5 classes | Tied with logistic regression on macro-F1, but a higher QWK in 4/5 and 5/5 folds |
| Task 2.1 population (D-028) | Cluster adopted pets only (10,790); adoption speed only used to evaluate and describe the clusters | The statement asks about adopted pets, and using speed would turn clustering into a weak supervised task |
| Task 2.1 features (D-029) | 17 pet and listing features; `State`, `Breed1` and `RescuerCount` only describe the clusters | We want groups of pets, not of places or rescuers; 176 one-hot breeds would swamp the distance |
| Task 2.1 scaling (D-030) | `log1p` on counts, [0, 1] scaling, one-hot × 1/√2, Euclidean distance | Each feature adds at most 1 to the squared distance; with z-scores, rare values such as videos dominate |
| Task 2.1 methods (D-031) | k-means (k = 2 to 10, `n_init=10`) and single, complete, average and Ward linkage; k = 3 by silhouette | Both clustering families from the syllabus; k chosen without the target |
| Task 2.1 evaluation (D-032) | Silhouette, Davies-Bouldin, Calinski-Harabasz; ARI, NMI, homogeneity and completeness against speed; permutation test and single-feature references | Internal and external metrics as the statement asks; "above chance" is not the same as "useful" |
| Task 2.2 question (D-033) | Cluster rescuers with at least 3 listings (1,003 rescuers) by how they list their pets, then compare adoption across groups | Shares need several listings to mean something; checked at 2, 5 and 10 listings |
| Task 2.2 features (D-034) | 13 per-rescuer aggregates (volume, species, age, declared care, presentation); no outcome used | Describes how a rescuer works, not where |
| Task 2.2 scaling and methods (D-035) | Shares in [0, 1]; skewed features `log1p` then [0, 1]; k-means and four linkages; k = 3 | Same reasoning as D-030 and D-031; k = 3 is best on silhouette and Davies-Bouldin and very stable |
| Task 2.2 evaluation (D-036) | Internal metrics; outcomes compared with η², a permutation test and single-feature references | Per-rescuer outcomes are numbers, not labels, so η² replaces ARI and NMI |

D-022 and D-024 to D-026 (the classifier set and the protocols for Tasks 1.2 and 1.3) are still marked "Proposed" in the log.

## Roadmap

| Milestone | Scope | Status |
|---|---|---|
| M1: Project setup and data understanding | Repo, docs, Kaggle research, data loading, data audit | Done, except team onboarding (#1) and Kaggle fact check (#6) |
| M2: EDA and preprocessing | Distributions, target balance, cleaning, encoding, feature construction | Done, except #10 |
| M3: Supervised learning | Baselines, 5 classifiers, binary, multiclass and cat vs. dog experiments | Done (optional ensemble #17 still open) |
| M4: Unsupervised learning | Clustering adopted pets, validation, rescuer profiles | Done |
| M5: Evaluation and interpretation | Model comparison, error analysis, critical discussion | Discussion done; README (#23) in progress |
| M6: Final notebook and submission | Final notebook, HTML export, `AA202627nn.zip` | In progress (#24, #25) |

Work is tracked in [GitHub Issues](https://github.com/amarialeitao/pet-adoption-ml/issues) and on the project board.

## Team

| Member | GitHub |
|---|---|
| Maria Leitão | [@amarialeitao](https://github.com/amarialeitao) |
| *To be added* | |
| *To be added* | |

## Academic submission

The deliverable is a ZIP named `AA202627nn.zip` (`nn` is the group number on Moodle) with the completed notebook, its HTML export with all outputs, and the files needed to reproduce the results. See [`submission/README.md`](submission/README.md).

## Contributing (team)

- One issue per task; branch names like `feat/eda-target-distribution`; open a pull request and ask a teammate to review it.
- Commits follow [Conventional Commits](https://www.conventionalcommits.org/), e.g. `feat(eda): plot adoption speed by pet type`.
- Record methodological choices in [`docs/DECISIONS.md`](docs/DECISIONS.md).

## References

- P. Flach. *Machine Learning: The Art and Science of Algorithms that Make Sense of Data.* Cambridge University Press, 2012. <http://people.cs.bris.ac.uk/~flach/mlbook/>
- G. James, D. Witten, T. Hastie, R. Tibshirani, J. Taylor. *An Introduction to Statistical Learning with Applications in Python.* Springer, 2023. <https://www.statlearning.com/>
- Kaggle. *PetFinder.my Adoption Prediction* (2019). <https://www.kaggle.com/c/petfinder-adoption-prediction/>
- scikit-learn user guide. <https://scikit-learn.org/stable/user_guide.html>

<sub>Academic project for *Aprendizagem Automática* (FCUL, 2026/27). The dataset belongs to PetFinder.my / Kaggle and is not redistributed here. No license has been chosen yet; see <a href="docs/DECISIONS.md">DECISIONS.md</a>.</sub>
