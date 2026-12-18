# Final discussion and conclusions (Tasks 1 and 2)

*AA 2026/27 · issue #22 · draft for the team's review*

This document is the critical discussion of the whole project. It is written to be pasted into the final notebook (issue #24), in the template's sections **1.3 Classification – Final Discussion and Conclusions** and **2.3 Clustering – Final Discussion and Conclusions**. Section 3 links both tasks and section 4 lists what we would do next.

**Ground rules for this text**

- Every number comes from an executed notebook in `notebooks/` (03 to 08). The source is given next to each number as `nb § section`, e.g. `04 §5` = `04_task1_1_binary.ipynb`, section 5. Nothing was re-run or estimated for this document.
- All scores are from **grouped cross-validation by `RescuerID`** (5 folds, seed 42) and, for Task 1, **nested** cross-validation (D-017, D-021). Unless noted, Task 1 numbers are "with `RescuerCount`" (D-015).
- We separate **findings** (shown by our experiments) from **hypotheses** (consistent with the results but not tested). Each part ends with a table that says which is which.

---

## 1.3 Classification – Final discussion and conclusions

### 1.3.1 Results in one table

Best models against the two baselines (D-019). Macro-F1 is the main metric (D-018); "±" is the standard deviation over the 5 outer folds.

| Target | Majority baseline (macro-F1) | Random baseline (macro-F1) | Best models (macro-F1) | Secondary metric | Chosen classifier |
|---|---|---|---|---|---|
| `ADOPTION` (2 classes) | 0.419 | 0.495 | SVM 0.669 ± 0.008, bagging 0.667 ± 0.012, logistic regression 0.665 ± 0.012 | ROC-AUC: SVM 0.773, LR 0.762, bagging 0.763 (baselines 0.50) | **Logistic regression** (D-023) |
| `AdoptionSpeed3` (3 classes) | 0.218 | 0.329 | LR 0.496 ± 0.017, SVM 0.496 ± 0.018 | QWK: SVM 0.347, LR 0.318 (baselines ≈ 0) | **RBF SVM** (D-027) |
| `AdoptionSpeed` (5 classes) | 0.087 | 0.196 | SVM 0.298, LR 0.292, Naive Bayes 0.289 | QWK: SVM 0.295, LR 0.265 | **RBF SVM** (D-027) |

Sources: `04 §5`, `05 §4`, `05 §7`.

Task 1.3 (cats and dogs separately): for the two best classifiers, "cat model + dog model" is **equal** to the joint model on all three targets (differences ≤ 0.004 macro-F1, `06 §4`).

### 1.3.2 What the results tell us

**Adoption can be predicted, but only moderately.** On rescuers never seen during training, the best models reach macro-F1 ≈ 0.67, balanced accuracy ≈ 0.70 and ROC-AUC ≈ 0.77 (`04 §5`). Every model beats both baselines, so the listing data does carry information. But even the best model flags many adopted pets as "not adopted": precision for "not adopted" is only about 0.47 at a recall of about 0.70 (`04 §6`). In practice, such a model could help a shelter **rank** listings that need attention. It could not decide on its own which pet will be adopted.

**Adoption speed is much harder.** With 5 classes the best macro-F1 is about 0.30 (random: 0.20), and with 3 classes about 0.50 (random: 0.33). QWK is between 0.25 and 0.35, which is weak to fair agreement beyond chance (`05 §4`). The difficulty is in two places (`05 §5`):

- **"Same day" (2.7% of the listings) is practically unpredictable** (per-class F1 ≤ 0.10). The class-weighted models find 30–40% of these listings, but only by predicting "same day" for many other listings too.
- **The middle classes overlap.** Nothing in a listing separates "adopted in week 2" from "adopted in month 2". The diagonal of the 5-class confusion matrices is only 0.17–0.37 for these classes. Still, 60–71% of the predictions are correct or off by one class (`05 §5`), so the models do learn the *order* of the classes to some extent.

**"Not adopted" is the signal that all three targets share.** It is the best-recognised class in the speed tasks too (`05 §5`). Most of what the models can learn is "will this pet be adopted at all?". "How fast?" adds little that the features can explain.

**Three classes are the better formulation.** A model trained directly on {fast, medium, not adopted} is as good on macro-F1 and better on QWK than a 5-class model whose predictions are merged afterwards (e.g. SVM: QWK 0.347 vs 0.319; `05 §6`). The finer labels add a class that is almost impossible to predict and split "medium" into two classes that cannot be separated.

**Specialised cat/dog models do not give a better overall classifier, but they reveal an interaction.** For the speed targets, cat-only models are consistently better for cats (+0.02 to +0.04 macro-F1 in 4–5 of 5 folds; e.g. SVM with 3 classes 0.430 → 0.470), while dog-only models are equal or slightly worse for dogs (SVM 0.525 → 0.510; `06 §3`). The joint models use "cat" as a strong signal for "fast": they predict "fast" for about half of all cats, while the true share is 28% (`06 §5`). Since gains for cats and losses for dogs cancel out, **we keep the joint models** as the main result and report the species effect as a finding. A hybrid (cat model for cats, joint model for dogs) looked attractive, but choosing it after seeing these test folds would be selection on the test data, so we did not adopt it (`06 §6`).

### 1.3.3 Choice of the best classifier, and why it differs between targets

The template asks us to choose the best classifier and justify it. We made **two different choices**, and we want to defend that explicitly:

- **`ADOPTION` → logistic regression (D-023).** The SVM, bagging and logistic regression are tied on the main metric. The SVM is only 0.004 macro-F1 better on average and wins in 3 of 5 folds (`04 §7`). The SVM's advantage on ROC-AUC is small (≈ 0.01) but consistent (5 of 5 folds). We chose logistic regression because it has the lowest train/test gap (0.010), balanced recall on both classes, interpretable coefficients and a run time 4–5 times shorter than the SVM (`04 §7`). When models perform equally well, we prefer the simplest one (Flach §1.3; ISLP §2.1.3).
- **Speed targets → RBF SVM (D-027).** Here the two models are tied on macro-F1 but **not** on QWK. The SVM is better on QWK in 4 of 5 folds (3 classes) and 5 of 5 folds (5 classes; `05 §7`). For an ordered target, QWK measures whether the mistakes are small, so this is a real reason to prefer the SVM.

The rule is the same in both cases: **take the simplest model unless a more complex one is consistently better on a metric that matters for the problem.** The alternative of using logistic regression for all of Task 1 would cost about 0.03 QWK on the speed targets (`05 §7`).

**What the chosen model learned** (`04 §7`, logistic regression coefficients): breed (e.g. "Mixed Breed" dogs negative; Persian, Siamese, Shih Tzu, Poodle positive), age, group size (`Quantity`) and fee (all negative), `RescuerCount` (positive), and "not sterilised" (positive). These are **associations, not causes**. Correlated inputs (age, sterilisation, vaccination; breed and type) share credit, so we do not read any single coefficient as an effect.

### 1.3.4 What mattered more than the choice of algorithm

The parameter studies (`04 §4`, `05 §3`) show a common pattern:

1. **Handling the imbalance mattered most.** Class weights (or equal priors for Naive Bayes) roughly **double** the recall of "not adopted" (e.g. logistic regression 0.32 → 0.69) and raise macro-F1 by 0.02–0.04, while ROC-AUC stays the same (`04 §4.1`, `§4.4`). Weighting moves the decision threshold; it does not add information. k-NN cannot be weighted in scikit-learn and ends up close to "always adopted" (recall of "not adopted" 0.30; `04 §6`).
2. **Complexity control came second.** Unpruned trees memorise the training folds (train macro-F1 1.00, test about 0.60). Leaves of about 100 listings, or bagging of 100 trees, fix this (`04 §4.1`, `§4.6`). Bagging gave the clearest gain of the whole comparison: +0.031 macro-F1 and +0.042 ROC-AUC over a single tree (`04 §5`), as the variance-reduction argument predicts (Flach ch. 11; ISLP §8.2.1).
3. **The fine-tuning of the good models mattered little.** Logistic regression gives the same result for any `C` ≥ 0.1 and for L1 or L2 (`04 §4.4`), and the outer folds pick very different `C` values (`05 §4`). The best SVM uses a small `gamma`, so its boundary is only mildly non-linear (`04 §4.5`). Most of the scores are limited by what the features contain, not by the algorithm.
4. **Accuracy would have picked the wrong model.** k-NN has the highest accuracy for `ADOPTION` (0.709) and the lowest macro-F1 (0.589; `04 §5`). This is why accuracy is reported for reference only (D-018).

### 1.3.5 Threats to validity

**Data leakage.** We identified four sources and handled each:

| Risk | What we did | Evidence |
|---|---|---|
| The same rescuer in training and test folds | `StratifiedGroupKFold` by `RescuerID` (D-017) | Random splits overestimate ROC-AUC by about 0.03–0.04 for a tree and k-NN, and by about 0.01 for logistic regression (`03 §4`) |
| Preprocessing fitted on all data | Encoders, rare-category grouping and scalers inside a `Pipeline` fitted per training fold (D-009, D-014) | By construction |
| Hyperparameters chosen on the test folds | Nested CV (D-021) | Nested scores are slightly lower than the best grid-search scores, e.g. tree 0.636 vs 0.647 (`04 §5`) |
| Duplicate listings | 9 rows removed (D-012) | `02_preprocessing.ipynb` |

One risk is only partly handled: **`RescuerCount` is computed on all listings** (D-015), including listings that may be in the test fold. It uses no target, and its gain survives grouped CV, so it is not just memorising rescuers. But a model in production would not know how many listings a new rescuer will post. We therefore report every result without it too. Without `RescuerCount`, macro-F1 drops by 0.01–0.02 for most models (`04 §5`) and up to 0.03 for the speed targets (`05 §4`), and the ranking of the models does not change, **except** that bagging becomes the best `ADOPTION` model (0.663 vs 0.658 for the SVM and 0.648 for logistic regression). The team discussed this on 18 Dec 2026 and kept logistic regression (D-023): the "with `RescuerCount`" setting stays the main one, and the bagging result is reported as a sensitivity check.

**Class imbalance.** It was handled with class weights only (D-020), with no resampling. All models predict with their default threshold. We did not tune a threshold for a specific cost of errors, which would be the next step if a shelter gave us the relative cost of a missed "not adopted" pet (`04 §8`).

**Label noise and target definition.** Some properties of the target limit any model:

- `AdoptionSpeed` is an **interval**, not a number of days. Pets adopted on day 8 and day 30 share a label, while pets adopted on day 7 and day 8 do not. This puts a ceiling on what any classifier can achieve for the middle classes.
- Some listings describe **several pets** (`Quantity` > 1; for example 20.6% of the listings in the "young, not vaccinated" cluster of Task 2.1, `07 §6`). The template does not say whether the speed refers to the first or the last pet adopted. *Hypothesis:* this adds noise to the speed labels of group listings. We did not test it.
- Class 4 only says "not adopted after 100 days". The data does not say what happened to these listings, so "not adopted" may mix different situations. This is also untested.

**Data errors.** After correct parsing, the data had fewer errors than we first thought (`reports/EDA_DIAGNOSTIC.md`). The errors that remain are small in number but systematic:

- 15 breed/species mismatches and 1,510 listings with `Breed2 = Breed1` were corrected (D-010, 1,525 rows changed in total). We set unknown breeds to 0 rather than guess, so some breed information is lost.
- 75% of adult ages are whole years (age heaping). Age is one of the clearest signals (EDA §6; `08 §7`), so its precision matters. Task 1 uses both `log1p(Age)` and an age band (`AgeBin`, chosen because of the heaping), but the heaping itself cannot be undone.
- `Vaccinated`, `Dewormed` and `Sterilized` are **declared, not verified**, and 12–13% are "not sure". We kept "not sure" as its own category, which turned out to define a whole cluster in Task 2.1 (`07 §6`).

**Statistical power.** Five outer folds give only five paired differences. We call a difference consistent only if it has the same sign in at least 4 of 5 folds, and we treat differences within about one standard deviation as ties (`04 §8`, `06 §6`). Several conclusions (the three tied `ADOPTION` models, the SVM vs logistic regression on macro-F1) are therefore stated as ties, not as rankings.

**Missing information.** Photos and description text are used only through counts (`PhotoAmt`, `DescLength`). The original competition data also had images and sentiment features, which our course dataset does not include (`docs/RESEARCH.md`). Using raw images or text would need methods outside the syllabus. We think this missing information is the main reason why scores stay moderate, but this is a hypothesis, since we cannot test it with our data.

### 1.3.6 Findings and hypotheses

| Statement | Status | Evidence |
|---|---|---|
| Listing features predict adoption better than chance, but only moderately (macro-F1 ≈ 0.67, ROC-AUC ≈ 0.77) | **Finding** | `04 §5` |
| Logistic regression, the RBF SVM and bagging are tied for `ADOPTION` | **Finding** (ties within noise) | `04 §7` |
| Adoption speed is much harder to predict; "same day" is practically unpredictable | **Finding** | `05 §4–5` |
| 3 classes are a better formulation than 5 | **Finding** | `05 §6` |
| Specialised models help cats on the speed targets, not dogs; overall no gain | **Finding** | `06 §3–4` |
| Class weights double the recall of "not adopted" without changing ROC-AUC | **Finding** | `04 §4` |
| Random splits overestimate performance because of shared rescuers | **Finding** | `03 §4` |
| The joint model gains little for dogs because dogs are the majority | Hypothesis | `06 §5` |
| Naive Bayes gains from specialising because its independence assumption fits better within one species | Hypothesis | `06 §5` |
| "Not sterilised" is positive because it stands for young age | Hypothesis | `04 §7`; EDA §6 shows the gap persists within age groups, so it is not fully explained |
| Photos and text would explain much of the remaining error | Hypothesis | Not testable with our data |
| Group listings and the interval target add label noise | Hypothesis | Not tested |

### 1.3.7 Conclusions (Task 1)

1. **Whether a pet is adopted can be predicted moderately well** from the listing data. The best models reach macro-F1 ≈ 0.67 and ROC-AUC ≈ 0.77 on unseen rescuers. We chose **class-weighted logistic regression**: it is tied with the best models and is simpler, more stable and interpretable.
2. **How fast a pet is adopted can hardly be predicted.** The best macro-F1 is 0.50 for 3 classes and 0.30 for 5 classes, with QWK about 0.30–0.35. We chose the **RBF SVM**, which makes smaller mistakes on the ordered classes. The useful signal is mostly "adopted or not".
3. **Separate cat and dog models do not improve the overall result**, but they show that species changes how the other features relate to speed, especially for cats.
4. **The evaluation protocol mattered as much as the algorithm.** Grouping by rescuer, nested CV, class weights and macro-F1 instead of accuracy all changed which conclusions we could honestly draw.

---

## 2.3 Clustering – Final discussion and conclusions

### 2.3.1 Results in one table

| | Task 2.1 – adopted pets | Task 2.2 – rescuers (our own question) |
|---|---|---|
| Units clustered | 10,790 adopted pets, 17 pet/listing features (D-028, D-029) | 1,003 rescuers with ≥ 3 listings (9,586 listings, 64% of all), 13 profile features (D-033, D-034) |
| Method and k | k-means, k = 3 (silhouette peak); Ward agrees (ARI 0.62) | k-means, k = 3 (silhouette and Davies–Bouldin); very stable (ARI ≥ 0.95 between starts) |
| Internal quality | Silhouette 0.20 | Silhouette 0.24 |
| What the clusters are | Declared care "not sure" / vaccinated and dewormed / young and not vaccinated (60% cats) | Cat rescuers with little declared care / dog rescuers with little declared care / mixed-species rescuers with full declared care and older pets |
| Link with the outcome | NMI ≤ 0.015 for every method and k; above chance (p ≤ 0.001), about as large as one single feature | η² = 2–4% for all rescuers (above chance, p ≤ 0.001); **13–25%** for the 200 rescuers with 10+ listings |

Sources: `07 §3–6`, `08 §4–7`.

### 2.3.2 Answer to Task 2.1: are there groups of adopted pets with similar adoption speed?

**No, not with these features and the methods of the course.** We found groups of adopted pets, but they all contain almost the same mix of speeds:

- **The structure is weak.** The best silhouette is 0.20, below the 0.25 that Kaufman and Rousseeuw's reading takes as "no substantial structure". Inertia has no elbow. Single-start k-means is unstable (median ARI 0.36–0.53 for k ≥ 3), and single and average linkage only isolate outliers through chaining (`07 §3–4`). The adopted pets form one continuous cloud with denser regions.
- **The groups are readable.** The three k-means clusters split mainly on declared veterinary care (R² 0.85–0.95 for the `Vaccinated` and `Dewormed` columns), then on species and age (`07 §6`). They are a useful description of the shelter population.
- **The groups do not separate speeds.** ARI and NMI are below 0.015 for every clustering against the 4 speed classes and the 2 groups, also for cats and dogs clustered separately (`07 §5`, `§7`). The link is above chance (permutation test, p ≤ 0.001), but the three clusters explain about as much about speed as `Sterilized` or `Type` alone (`07 §5.1`). The largest gap is 36% vs 27% of pets adopted in the first week, between the "young, not vaccinated" and "vaccinated" clusters.

This negative result **agrees with Task 1**: if supervised models reach only macro-F1 ≈ 0.50 on 3 speed classes, groups built without the speed label are not expected to line up with it.

### 2.3.3 Answer to Task 2.2: are there types of rescuers, and do they differ in adoption?

We changed the unit of analysis from the pet to the rescuer, because the rescuer was the strongest single signal in Task 1 (D-015) and the reason we had to group the folds (D-017).

- **There are three types of rescuer, defined by species and declared care**, not by volume or presentation (R² ≤ 0.04 for photos, description, fee, video and number of listings; `08 §6`). The solution is stable across starts and across the minimum-listing threshold (ARI 0.93 at 2 and 5 listings; `08 §8`), but the structure is again weak (silhouette 0.24).
- **The types differ in adoption, modestly for rescuers in general and clearly for established ones.** Cat rescuers have the best outcomes (80% of listings adopted, 33% in the first week, on average per rescuer) and full-care rescuers the worst (70%, 21%; `08 §7`). For all 1,003 rescuers, the clusters explain 2–4% of the variance. For the 200 rescuers with 10+ listings, they explain 13% of the adoption rate, 25% of the first-week rate and 20% of the mean speed (`08 §7.4`).
- **Most of the gap is "who is listed", not "who lists".** Within the same species and age band, listings from full-care rescuers are adopted as often as the others, except for adult animals (`08 §7.2`). Full-care rescuers list more adult pets and more dogs, which are adopted less wherever they are listed.
- **Rescuer size is not a type.** Among rescuers with 3+ listings, `n_listings` explains under 1% of every outcome (`08 §7`). The `RescuerCount` effect of Task 1 is mostly the difference between one-off listers (56% adopted) and everyone else (`08 §1`).

### 2.3.4 Critical discussion

**Our choices shape the clusters.** Clustering has no target to tell us which features matter, so the features, encoding and scaling are part of the model:

- With z-scores, k-means spent a whole cluster on the 4% of pets with a video (`07 §2`). This is why we scaled every feature to [0, 1] (D-030).
- Even with equal ranges, features with many extreme values (species, declared care) have the largest variance and drive k-means (`08 §3`).
- `Vaccinated`, `Dewormed` and `Sterilized` describe related facts, so declared care counts about three times in the distance (`07 §8.3`). Different weights would give different clusters.

So our clusters are **one reasonable description**, not *the* structure of the data.

**"Statistically significant" is not the same as "useful".** With 10,790 pets, even a tiny link passes a permutation test. We therefore always compared the clusters with single features (D-032, D-036), and this comparison is what shows how small the links are.

**Internal metrics must be read with cluster sizes.** Single linkage had the best Davies–Bouldin (≈ 0.7) only because a cluster of one pet has zero spread (`07 §4`). In Task 2.2, single and average linkage had the highest silhouettes (0.30–0.32) with a cluster of 1–2 rescuers (`08 §5`).

**Noisy outcomes cap what any grouping can explain.** A rescuer with 3 listings can only have an adoption rate of 0, ⅓, ⅔ or 1. This is why η² is low for all rescuers and much higher for large ones (`08 §7.4`). The 2–4% values should be read as lower bounds.

**Methods within the syllabus.** k-means and Ward look for compact, roughly spherical clusters. Density-based methods could find other shapes, but they are outside the course. A Gower distance would handle mixed data more naturally, but it is not in scikit-learn, and the average and complete linkages it would need already did poorly here (`07 §8.3`).

**Observational data.** Neither task can show causes. We cannot say that declaring less care, or listing cats, would make adoption faster.

### 2.3.5 Findings and hypotheses

| Statement | Status | Evidence |
|---|---|---|
| Adopted pets and rescuers both have weak cluster structure (silhouette 0.20 and 0.24) | **Finding** | `07 §3`, `08 §4` |
| Pet clusters are defined by declared care, species and age | **Finding** | `07 §6` |
| Pet clusters are not related to adoption speed beyond the level of one single feature | **Finding** | `07 §5` |
| Rescuer types are defined by species and declared care, not by size or presentation | **Finding** | `08 §6` |
| Rescuer types are clearly linked to outcomes for rescuers with 10+ listings | **Finding** | `08 §7.4` |
| The lower adoption of full-care rescuers is mostly due to the age and species of their pets | **Finding** for young pets; adults remain different | `08 §7.2` |
| Vaccination does not itself slow adoption (the "vaccinated" cluster is older and has more dogs) | Hypothesis | `07 §6` |
| Large cat rescuers do better because of something besides species (e.g. reputation) | Hypothesis | `08 §7.4`: the species-and-age check was not repeated for large rescuers |

### 2.3.6 Conclusions (Task 2)

1. **Clustering describes the data well but does not explain adoption speed.** The adopted pets split into three readable groups by declared care, species and age, and these groups have almost the same mix of speeds.
2. **Rescuers form three types by species and declared care.** These types are associated with adoption outcomes, clearly so for established rescuers. Most of the difference comes from which pets they list.
3. **Both results are honest negatives or partial positives, and they agree with Task 1**: the features contain limited information about *how fast* a pet is adopted, and that information does not organise the pets into separate groups.

---

## 3. Across both tasks

The supervised and unsupervised analyses point the same way:

- **The signal is in "adopted or not", much less in "how fast".** Task 1 predicts adoption moderately and speed poorly. Task 2 finds no groups with distinct speeds.
- **The same factors keep coming back**: age, species, declared care (sterilisation in particular) and the rescuer. They appear in the logistic regression coefficients (`04 §7`), the species interaction (`06 §5`), the pet clusters (`07 §6`) and the rescuer types (`08 §6`).
- **The rescuer is both a source of leakage and a source of signal.** Task 1 had to group by rescuer to avoid optimistic scores. Task 2.2 shows why: rescuers have consistent styles (species, care) shared by all their listings.
- **A simple, correctly evaluated model was enough.** The more flexible models (RBF SVM with small `gamma`, bagging) gained at most about 0.01 over logistic regression on `ADOPTION`.

## 4. What we would do next (within the syllabus)

These were not done; they are listed so the limitations above are not read as oversights.

1. **Tune the decision threshold** of the `ADOPTION` model for a given cost of errors (Task 1.1).
2. **Use the order of the speed classes when learning**, e.g. regression on the class number with cut-off thresholds, instead of only through QWK (Task 1.2).
3. **Evaluate the hybrid species model** (cat model for cats, joint model for dogs) with its own nested CV (Task 1.3).
4. **Re-weight the declared-care features** (e.g. 1/3 each) and check how the clusters change (Task 2).
5. **Repeat the species-and-age check for large rescuers** only (Task 2.2).

---

*Decision status:* all decisions used in this discussion are accepted in `docs/DECISIONS.md` (D-033 to D-036 for Task 2.2 on 18 Dec 2026).
