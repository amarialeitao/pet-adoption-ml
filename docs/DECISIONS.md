# Decision log

Record every significant decision here so the team can defend it in the notebook. Newest first.

| # | Date | Decision | Reason | Status |
|---|---|---|---|---|
| D-021 | 2026-12-04 | Tune hyperparameters with `GridSearchCV(cv=make_cv(), scoring="f1_macro")` fitted with `groups=RescuerID` on the training data; check the final chosen models with nested CV | Scores from the folds used to choose hyperparameters are optimistic | **Accepted** (team, 4 Dec 2026) |
| D-020 | 2026-12-04 | Handle class imbalance with `class_weight="balanced"` where the classifier supports it; no resampling | Within the syllabus, applied inside the folds; resampling would need team approval (COURSE_SCOPE) | **Accepted** (team, 4 Dec 2026) |
| D-019 | 2026-12-04 | Report two `DummyClassifier` baselines (majority class, stratified random) for every target | Any model must beat "no learning"; majority class gives 72% accuracy on `ADOPTION` | **Accepted** (team, 4 Dec 2026) |
| D-018 | 2026-12-04 | Main metric **macro-F1** for all targets. Also: `ADOPTION` balanced accuracy, recall of "not adopted", ROC-AUC; `AdoptionSpeed`/`AdoptionSpeed3` balanced accuracy and quadratic weighted kappa (QWK); accuracy for reference only | Accuracy rewards ignoring the minority class (k-NN: 72.5% accuracy, 25% recall of "not adopted"); QWK respects the order of the speed classes and is a scikit-learn metric (`cohen_kappa_score`) | **Accepted** (team, 4 Dec 2026) |
| D-017 | 2026-12-04 | Evaluate with 5-fold `StratifiedGroupKFold` grouped by `RescuerID` (shuffled, seed 42); plain stratified k-fold only to show the gap | Random splits overestimate ROC-AUC on unseen rescuers by ~0.03–0.04 for a tree and k-NN (`notebooks/03_evaluation_protocol.ipynb` §4) | **Accepted** (team, 4 Dec 2026) |
| D-016 | 2026-12-04 | Shared Task 1 inputs: 23 columns (8 nominal one-hot, 5 ordinal, 6 skewed with `log1p`, 4 binary), all standardised except binaries; `Breed2`, `Color2`, `Color3`, `VideoAmt` only through constructed features; identifiers and raw text never used | One pipeline for every classifier keeps comparisons fair; scaling is needed by k-NN, SVM, logistic regression and MLP and harmless for trees (`notebooks/02_preprocessing.ipynb` §5) | **Accepted** (team, 4 Dec 2026) |
| D-015 | 2026-12-04 | Keep `RescuerCount` (listings per rescuer, computed on all rows) and report Task 1 results with and without it | Clearest univariate signal (63% → 83% adoption); uses no target, but counts listings that may be in the test fold, and a fold-only count is meaningless under grouped CV | **Accepted** (team, 4 Dec 2026) |
| D-014 | 2026-12-04 | Group breeds and states with < 1% of the training rows into one "infrequent" category, inside the pipeline (`OneHotEncoder(min_frequency=0.01)`) | 176 breeds, 3 cover 72%; grouping learned per fold avoids leakage; keeps 12 breeds and 6 states | **Accepted** (team, 4 Dec 2026); threshold can still be tuned |
| D-013 | 2026-12-04 | 3-class `AdoptionSpeed3` = {0–1, 2–3, 4} (fast, medium, not adopted) | Suggested by the template; class 0 alone is 2.7% | **Accepted** (team, 4 Dec 2026) |
| D-012 | 2026-12-04 | Drop duplicate listings (identical except `PetID`), keeping the first, after the other fixes | Same pet could fall in train and test folds; 9 rows removed (8 from the EDA + 1 that became identical after the breed fix) | **Accepted** (team, 4 Dec 2026) |
| D-011 | 2026-12-04 | Placeholder names ("No Name", "Unknown", "-", single characters…) become missing; no imputation of `Name` | They mean "no name"; `Name` is only used through `HasName` (166 rows changed) | **Accepted** (team, 4 Dec 2026) |
| D-010 | 2026-12-04 | Breed of the wrong species → 0 (unknown); `Breed2 == Breed1` → 0; `Breed1 = 0` with a `Breed2` → promote `Breed2` | Guessing the real breed would invent data; a repeated breed is not a mix (1,525 rows changed) | **Accepted** (team, 4 Dec 2026) |
| D-009 | 2026-12-04 | Split preprocessing: deterministic cleaning and feature construction once on all data; anything learned from data (encoding, grouping, scaling) inside a scikit-learn `Pipeline` fitted per training fold | Prevents test-fold information leaking into training (EDA diagnostic §8) | **Accepted** (team, 4 Dec 2026) |
| D-008 | 2026-12-04 | Use scikit-learn only (no Orange3) | Team decision; one code-based workflow, no workflow files to deliver | Accepted |
| D-007 | 2026-11-27 | Load the data only through `src/preprocessing/loader.py`; never edit the raw CSV | `read_csv` mis-parses the file; the earlier simple parser produced fake missing values and invalid codes (see `docs/DATA_DICTIONARY.md`) | Accepted |
| D-006 | 2026-11-27 | Replace `notebooks/AA_202627_Project.ipynb` with the professor's updated version (26 Nov 2026) and keep the HTML in `docs/assignment/` | The professor published a clarified statement; the template had not been edited by the team yet | Accepted |
| D-005 | 2026-11-24 | Define `ADOPTION = 1` for `AdoptionSpeed` ∈ {0,1,2,3} and 0 for 4 | The first template wrote [0,4]; value 4 means "no adoption after 100 days" | **Accepted** — confirmed by the professor's updated template (26 Nov 2026) |
| D-004 | 2026-11-24 | Do not add a license for now | Course materials and Kaggle data have their own terms; choose a license for *our* code later as a team | Accepted |
| D-003 | 2026-11-24 | Include the professor's notebook template in `notebooks/`; exclude the data files and lookup tables | The template is the deliverable we edit. The CSV files derive from Kaggle competition data whose redistribution terms we could not confirm, and no permission from the professor is recorded | Accepted — revisit if the professor allows publishing the data |
| D-002 | 2026-11-24 | Repository name `pet-adoption-ml` (instead of the longer name proposed in CLAUDE.md) | Shorter, cleaner name chosen by the repo owner | Accepted |
| D-001 | 2026-11-24 | English for all repository content; Conventional Commits; issues + project board for tracking | International team; consistent history | Accepted |

## Template

```markdown
| D-XXX | YYYY-MM-DD | What was decided | Why (evidence, alternatives considered) | Proposed / Accepted / Superseded by D-YYY |
```
