# Course scope

The project must stay within the syllabus of *Aprendizagem Automática 2026/27*. A simpler model that is correctly evaluated and well explained is worth more than a stronger model the course did not cover.

## Syllabus

| Topic | Contents |
|---|---|
| Fundamentals | Concepts and terminology; supervised vs. unsupervised learning; model learning, evaluation and selection |
| Tree models | Decision trees |
| Distance-based models | k-NN classification and regression; distance-based clustering; hierarchical clustering |
| Probabilistic models | Naive Bayes |
| Linear models | Regression; regularised models; perceptron; support vector machines; kernels and nonlinear extensions |
| Neural networks | Multilayer networks; backpropagation |
| Ensembles | Voting; bagging; boosting; stacking |
| Hands-on ML | Feature transformation, construction and selection; model learning, evaluation and selection |

## The assignment's classifier families

Task 1 needs **5 classifiers from at least 3** of these families (plus optionally one ensemble):

| Family | Candidates (scikit-learn) |
|---|---|
| Tree | `DecisionTreeClassifier` |
| Probabilistic | `GaussianNB`, `CategoricalNB`, `BernoulliNB` |
| Distance-based | `KNeighborsClassifier` |
| Linear | `LogisticRegression`, `Perceptron`, `SGDClassifier`, `LinearSVC`, `SVC` (kernels) |
| Ensemble (optional) | `VotingClassifier`, `BaggingClassifier`, `AdaBoostClassifier`, `StackingClassifier` |
| Neural network | `MLPClassifier` (in the syllabus, but not one of the four required families) |

## Clustering (Task 2)

`KMeans`, `AgglomerativeClustering` (single / complete / average / Ward linkage), with internal metrics (silhouette, Davies–Bouldin, Calinski–Harabasz) and external metrics against `AdoptionSpeed` (adjusted Rand index, normalised mutual information, homogeneity / completeness, purity).

## Syllabus check of our decisions

Every preprocessing, evaluation and clustering decision (D-009 to D-021, D-028 to D-036), checked against the syllabus and the professor's statement (`AA_202627_Project.ipynb`, 26 Nov 2026).

| Decision | Technique | Classification | Basis |
|---|---|---|---|
| D-009, D-016 | Pipelines; one-hot encoding, scaling, `log1p` | Within syllabus | Hands-on ML: feature transformation |
| D-010, D-011, D-012 | Correcting inconsistencies, placeholder values, duplicates | Within syllabus | Statement: "data can contain errors/typos, whose correction might improve the analysis" |
| D-013, D-014, D-016 | Grouping classes and rare categories; binning `Age` | Within syllabus | Statement: grouping values "in categories (aggregation into bins)"; 3 classes suggested for `AdoptionSpeed` |
| D-015, D-016 | Constructed features (`RescuerCount`, `HasName`, …) | Within syllabus | Hands-on ML: feature construction |
| D-017 | Stratified **grouped** k-fold by `RescuerID` | Within syllabus (a variant of cross-validation) | Statement requires cross-validation; grouping is a justified choice of folds to avoid leakage, explained in `03_evaluation_protocol.ipynb` |
| D-018 | Macro-F1, balanced accuracy, recall, ROC-AUC, confusion matrices | Within syllabus | Model evaluation; statement asks for several measures, per-class results and confusion matrices |
| D-018 | Quadratic weighted kappa | Potentially within syllabus (approved by the team) | An evaluation **metric**, not a model; it accounts for the order of the `AdoptionSpeed` classes, as the statement asks for "more adequate" metrics. Secondary metric only; must be explained in the notebook |
| D-019 | Dummy baselines | Within syllabus | Model evaluation |
| D-020 | `class_weight="balanced"` | Within syllabus | Statement: class imbalance must be taken into consideration; reweighting classes inside the learner, no resampling |
| D-021 | Grid search; nested cross-validation | Within syllabus | Model selection: hyperparameters chosen by cross-validation, kept separate from the final estimate |
| D-028, D-029 | Choosing the population and the clustering features; target kept out | Within syllabus | Hands-on ML: feature selection; unsupervised learning |
| D-030 | `log1p`, min–max scaling, one-hot weighting, Euclidean distance | Within syllabus | Feature transformation; distance-based models (choice of distance and scaling) |
| D-031 | k-means; agglomerative clustering (single, complete, average, Ward) | Within syllabus | Distance-based clustering; hierarchical clustering |
| D-032 | Silhouette, Davies–Bouldin, Calinski–Harabasz; ARI, NMI, homogeneity/completeness | Within syllabus | Statement asks for internal and external clustering metrics |
| D-032 | Permutation test of NMI | Potentially within syllabus | A resampling check of an evaluation metric (shuffle the labels, recompute the metric), not a model; it only tells whether a metric value could arise by chance. Must be explained in the notebook (it is, §5.1) |
| D-033, D-034 | Aggregating listings into one profile per rescuer (shares, means, medians); outcome kept out | Within syllabus | Hands-on ML: feature construction and selection |
| D-035 | `log1p`, min–max scaling, Euclidean distance; k-means and agglomerative clustering | Within syllabus | Distance-based clustering; hierarchical clustering (same methods as D-030/D-031) |
| D-036 | η² (correlation ratio) of rescuer outcomes by cluster; NMI; permutation test | Within syllabus (η²); potentially within (permutation test, as D-032) | η² is the R² of predicting a numeric outcome by its cluster mean (ISL §3.1.3, regression evaluation); used only to describe clusters, not as a model |

No decision uses an outside-syllabus technique.

## Rule for anything else

Every technique proposed from outside research is classified as:

1. **Within syllabus** — use freely.
2. **Potentially within syllabus** — discuss as a team, record the decision in [`DECISIONS.md`](DECISIONS.md).
3. **Outside syllabus** — do not use in the final solution without explicit team approval (and a clear justification in the notebook).

See [`RESEARCH.md`](RESEARCH.md) §5 for the classification of Kaggle techniques. Examples of *outside syllabus*: XGBoost, LightGBM, CatBoost, CNN image features, transformer text models.

## Bibliography

1. P. Flach, *Machine Learning: The Art and Science of Algorithms that Make Sense of Data*. <http://people.cs.bris.ac.uk/~flach/mlbook/>
2. G. James et al., *An Introduction to Statistical Learning with Applications in Python*. <https://www.statlearning.com/>
