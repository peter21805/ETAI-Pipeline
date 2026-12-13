# Baseline Predictive Pipeline -- ETAI

20231714 - Pedro Gomes

## Pipeline progress

| Week | What was added | Best model | Score |
|---|---|---|---|
| W2 | Baseline: LR and DT | Logistic regression | accuracy 0.68 |
| W3 | Cleaning pipeline | Logistic regression | accuracy 0.68 |
| W4 | Preprocessing + cross-validation | Logistic regression | accuracy 0.67 (CV) |
| W6 | Ensembles (RF, ORF, AdaBoost), Optuna tuning, nested CV | AdaBoost (tuned) | accuracy 0.682 ± 0.011 (nested CV) |
| W7–8 | ROC AUC as selection metric, feature selection (VoteSelector), NB, GB, HGB, XGBoost | Gradient boosting (tuned) | ROC AUC 0.726 ± 0.013 (nested CV) |
| W9 | Option B: 3-class target `score_text`, binary assumptions fixed | XGBoost, no feature selection (3-class) | ROC AUC OvR 0.764 ± 0.009 (nested CV) |
| W10 | Numeric imputer as a config setting (median / mean / knn / iterative / random_forest); final model saved; `predict.py` | XGBoost (tuned), median imputer | ROC AUC 0.725 ± 0.012 (nested CV) |
| W11 | `AnomalyScore` step (Isolation Forest / LOF score as a feature), `anomaly` section in the config | XGBoost (tuned), median imputer, no anomaly score (unchanged) | ROC AUC 0.725 ± 0.012 (nested CV) |
| W12 | `src/explain.py`: permutation importance, SHAP and LIME for the final model; `explain` section in the config | XGBoost (tuned), median imputer (unchanged) | ROC AUC 0.725 ± 0.012 (nested CV) |

Week 2:

LR: LR is not overfitting and the accuracy is 68%.
DT: DT is overfitting and the accuracy is 63%.

Current best model: LR because the accuracy is higher than in the DT and it is not overfitting. 

Week 3:

Added cleaning pipeline


After clean-up:
LR - Accuracy still at 68%, however f1-score increased 1% for 0 and decreased 1% for 1.

DT - Accuracy now at 64%. Still overfitting.

Best model: Still LR for the same reasons as before.


Week 4:

Added Preprocessing + CV

Dummy - Accuracy at 55%. Baseline

LR - Accuracy at 67%. Pretty much the same than before CV.

DT - Accuracy at 61%. Lower accuracy and it is still overfitting. Accuracy is lower than before CV.

RF - Accuracy at 65% but the model is overfitting.

Best Model: LR. Best accuracy and no overfitting.

Week 6:

Added ensembles: Random Forest, Oblique Random Forest and AdaBoost (new model types in src/model.py + search spaces in config.yaml), all tuned with Optuna (30 trials) and evaluated with nested CV.

### Ensembles
| Model | Default: CV mean ± std (gap) | Tuned: nested CV mean ± std (gap) | Tuning score (best trial) | Chosen hyperparameters |
|---|---|---|---|---|
| Dummy (baseline) | 0.549 ± 0.000 (-0.000) | — | — | — |
| Logistic regression | 0.672 ± 0.013 (+0.003) | — | — | — |
| Decision tree | 0.610 ± 0.018 (+0.085) | 0.672 ± 0.017 (+0.013) | 0.679 | max_depth=6, min_samples_leaf=101, criterion=gini |
| Random forest | 0.650 ± 0.019 (+0.082) | 0.680 ± 0.013 (+0.010) | 0.682 | max_depth=5, min_samples_leaf=3, max_features=sqrt |
| Oblique random forest | 0.647 ± 0.011 (+0.114) | 0.679 ± 0.013 (+0.013) | 0.683 | max_depth=6, min_samples_leaf=3, n_components=5 |
| AdaBoost | 0.676 ± 0.012 (+0.006) | 0.682 ± 0.011 (+0.006) | 0.686 | max_depth=2, n_estimators=366, learning_rate=0.31 |

I would choose AdaBoost: it has the best nested CV score (0.682) and the smallest gap (+0.006). However, its lead is not bigger than the fold-to-fold std (~0.011–0.013): it is only 0.002–0.003 above the two forests and 0.010 above logistic regression, so all tuned models are basically tied. The chosen hyperparameters mostly match how each model works: AdaBoost picked very shallow trees (depth 2), i.e. weak learners, because boosting reduces bias by adding many of them. I would report AdaBoost with its nested CV score, 0.682 ± 0.011, not the best-trial score 0.686, which is optimistic.

Best Model: AdaBoost (tuned). Best nested CV accuracy and no overfitting, but the difference to RF/ORF/LR is within the noise.


Week 7 and 8:

Changes: selection metric is now ROC AUC (instead of accuracy), feature selection with VoteSelector (min_votes tuned together with the model), new models Naive Bayes, Gradient Boosting, HistGradientBoosting and XGBoost.

### Boosting + all models (ROC AUC)
| Model | Default: CV mean ± std (gap) | Tuned: nested CV mean ± std (gap) | Tuning score (best trial) | Chosen hyperparameters |
|---|---|---|---|---|
| Dummy (baseline) | 0.500 ± 0.000 (+0.000) | — | — | — |
| Logistic regression | 0.716 ± 0.011 (+0.000) | — | — | — |
| Naive Bayes | 0.704 ± 0.015 (+0.001) | 0.708 ± 0.013 (+0.001) | 0.708 | var_smoothing=0.099, min_votes=2 |
| Decision tree | 0.657 ± 0.035 (+0.117) | 0.718 ± 0.014 (+0.016) | 0.720 | max_depth=5, min_samples_leaf=129, criterion=gini, min_votes=3 |
| Random forest | 0.672 ± 0.031 (+0.102) | 0.722 ± 0.013 (+0.012) | 0.724 | max_depth=6, min_samples_leaf=85, max_features=1.0, min_votes=3 |
| Oblique random forest | 0.672 ± 0.033 (+0.106) | 0.724 ± 0.012 (+0.014) | 0.725 | max_depth=23, min_samples_leaf=169, n_components=10, min_votes=2 |
| AdaBoost | 0.721 ± 0.014 (+0.005) | 0.723 ± 0.012 (+0.008) | 0.725 | max_depth=2, n_estimators=393, learning_rate=0.077, min_votes=1 |
| Gradient boosting | 0.723 ± 0.011 (+0.019) | **0.726 ± 0.013 (+0.005)** | 0.726 | n_estimators=171, learning_rate=0.015, max_depth=3, min_samples_leaf=19, subsample=0.53, min_votes=3 |
| HistGradientBoosting | 0.710 ± 0.015 (+0.051) | 0.725 ± 0.013 (+0.008) | 0.726 | max_iter=82, learning_rate=0.11, max_leaf_nodes=4, min_samples_leaf=7, l2≈0, min_votes=1 |
| XGBoost | 0.721 ± 0.013 (+0.027) | 0.725 ± 0.012 (+0.006) | 0.726 | n_estimators=156, learning_rate=0.18, max_depth=5, min_child_weight=2.3, subsample=0.67, colsample_bytree=0.62, gamma=3.5, min_votes=1 |

Gradient boosting has the best nested CV ROC AUC (0.726) and the smallest gap (+0.005), so it would be my choice. But, as in week 6, the lead is not real: the 7 tuned tree models are all between 0.718 and 0.726, a spread of 0.008, which is smaller than the fold-to-fold std (~0.012–0.013). Even logistic regression without tuning (0.716) is only 0.010 below. The optimism check is ~0 for every model (best-trial score ≈ nested CV score), so with 30 trials the tuning is not overfitting the CV.


### Fairness: false positive rate by race (out-of-fold, threshold 0.5)
| Model | Accuracy | Recall (class 1) | FPR African-American | FPR Caucasian | Difference |
|---|---|---|---|---|---|
| COMPAS score | — | — | 0.45 | 0.23 | 0.22 |
| Logistic regression | 0.667 | 0.66 | 0.42 | 0.24 | 0.18 |
| Naive Bayes | 0.631 | 0.28 | 0.13 | 0.05 | 0.08 |
| Decision tree | 0.670 | 0.59 | 0.34 | 0.20 | 0.14 |
| Random forest | 0.670 | 0.62 | 0.37 | 0.22 | 0.15 |
| Oblique random forest | 0.678 | 0.56 | 0.30 | 0.16 | 0.14 |
| AdaBoost | 0.678 | 0.57 | 0.31 | 0.17 | 0.14 |
| Gradient boosting | 0.681 | 0.56 | 0.29 | 0.16 | 0.13 |
| HistGradientBoosting | 0.673 | 0.66 | 0.41 | 0.25 | 0.16 |
| XGBoost | 0.680 | 0.57 | 0.30 | 0.16 | 0.14 |

All models have a lower FPR gap than COMPAS, but African-Americans who did not reoffend are still flagged about 1.8–2x more often than Caucasians, in every model, even though race is not used as a feature (age and priors_count carry it). The FPR mostly follows how many positives a model predicts: the models with class_weight=balanced (LR, HGB) have the highest recall and the highest FPRs, and Naive Bayes has the lowest FPRs only because it almost never predicts 1 (recall 0.28). So these numbers depend on the 0.5 threshold, which is not tuned yet. Accuracy is ~0.68 for the best models, the same as week 6 (0.682 for AdaBoost), so the new boosting models did not improve on it.

Best Model: Gradient boosting (tuned), 0.726 ± 0.013 ROC AUC (nested CV), no overfitting. The difference to the other boosting models, the forests and even logistic regression is within the noise. 


Week 9:

Option B (new kind of target): the pipeline now also predicts COMPAS's own risk category `score_text` (Low / Medium / High), with its own config. Every binary assumption was fixed so that the same code handles 2 and 3 classes; the binary COMPAS run gives exactly the same numbers as before.

## Beyond COMPAS (option B: three classes)

### How to run

```
python main.py                          # binary COMPAS (config.yaml), unchanged
python main.py config_multiclass.yaml   # three classes, results in results_multiclass/
```

`config_multiclass.yaml` differences from `config.yaml`:
- target `score_text`, with `class_order: ["Low", "Medium", "High"]` (mapped to 0, 1, 2);
- not features: `decile_score` (the same score as a number, 1–10: it gives the answer away) and `two_year_recid` (measured two years *after* the score was given, so it was not known at that time). `race` is only used for the fairness report, as before;
- metrics `accuracy`, `balanced_accuracy`, `f1_macro`, `precision_macro`, `recall_macro`, `roc_auc_ovr`; selection metric `roc_auc_ovr`;
- its own output folder `results_multiclass/`.

### What broke, why, and how I fixed it

| # | Where | What broke | Why | Fix |
|---|---|---|---|---|
| 1 | `main.py` | Always read `config.yaml` | The config path was hardcoded | Config file as a command-line argument, default `config.yaml` |
| 2 | `main.py` | XGBoost crashed: "Invalid classes inferred from unique values of `y`. Expected: [0 1 2], got ['High' 'Low' 'Medium']" | XGBoost needs integer classes; COMPAS's target was already 0/1 | `data.class_order` maps the labels to 0..k-1. Configs without it keep their target unchanged |
| 3 | `cross_validate_pipeline()`, `nested_cross_validate()` | Out-of-fold probabilities kept only `predict_proba(X)[:, 1]`, i.e. P(Medium). **No error** | One column = "probability of class 1" only makes sense for 2 classes | Keep the whole probability matrix (one column per class) |
| 4 | `oof_classification_report()` | Threshold 0.5 and a hardcoded 2 × 2 confusion matrix | With 3 classes there is no single threshold | 2 classes: column 1 ≥ 0.5 as before; more: class with the highest probability (argmax). k × k matrix with class names |
| 5 | `fairness_report()` | FPR defined as `y_true == 0`; comparison with COMPAS's `score_text` when `score_text` is the target itself | "False positive" assumed a yes/no target | FPR for a chosen class (default the last one, High): "not truly High, but predicted High", per group. COMPAS comparison skipped when the target is `score_text` |
| 6 | Target encoder (`src/preprocessing.py`) | `TargetEncoder(target_type="binary")` gave **one meaningless column per feature, no error** | One mean of the target per category only works for yes/no | `target_type="auto"`: binary for 0/1 (unchanged), one column per class for 3 classes (`sex_0`, `sex_1`, `sex_2`, ...) |
| 7 | `VoteSelector` (`src/model.py`) | Crash: liblinear does not support 3 classes. Also `lasso.coef_[0]` would only read the Low-vs-rest coefficients | L1 voter written for one yes/no model | One L1 model per class (that class vs the rest); a feature is "used" if **any** class's model keeps it, because a feature that only separates one class is still useful. With 2 classes it is the same single model as before |
| 8 | `save_scores()` (`src/results.py`) | Crash at the end of every run: `EmptyDataError` | An empty `runs.csv` already existed in the new output folder | An empty file counts as "no runs yet" |

Check: during the fixes and again at the end, I re-ran the binary config (tuning off) and compared it with a run from before the changes: same scores, same confusion matrix, same fairness numbers, same features kept (2 of 10). Only the wording of the fairness subtitle changed.

Data note: in the raw data about 10 rows have a `score_text` that contradicts COMPAS's own rule (e.g. decile 1–2 labelled High, decile 9–10 labelled Low), plus 6 rows with an invalid decile. With `score_text` as the target these are probably wrong labels. I left them in: about 10 of 7,214 rows.

### Results (nested CV, 30 Optuna trials, same folds for every run)

| Run | ROC AUC (OvR) | Accuracy | Macro F1 | Medium recall | FPR "High" African-American / Caucasian |
|---|---|---|---|---|---|
| Dummy (always Low) | 0.500 | 0.54 | 0.23 | 0.00 | — |
| XGBoost, feature selection on | 0.759 ± 0.010 | **0.631 ± 0.007** | 0.522 ± 0.018 | 0.22 | 0.10 / 0.06 |
| XGBoost, feature selection off | **0.764 ± 0.009** | 0.630 ± 0.004 | 0.525 ± 0.009 | 0.23 | 0.10 / 0.05 |
| HistGradientBoosting, class_weight balanced | 0.749 ± 0.011 | 0.583 ± 0.012 | 0.542 ± 0.010 | **0.42** | 0.18 / 0.10 |
| Random forest, class_weight balanced | 0.748 ± 0.014 | 0.591 ± 0.008 | **0.544 ± 0.008** | 0.39 | 0.18 / 0.10 |
| *Target* | ≥ 0.75 | ≥ 0.63 | ≥ 0.53 | | |

No run reaches all three targets at the same time. The unweighted XGBoost runs reach ROC AUC and accuracy but stay just under 0.53 macro F1 (0.525 at best); the balanced runs reach macro F1 but lose about 4 points of accuracy and fall just under 0.75 ROC AUC. My best overall run is XGBoost without feature selection (2 of 3 targets, best ROC AUC). The gap is a trade-off between the metrics rather than a missing feature: the next step would be moderate class weights (e.g. `class_weight: {1: 1.5, 2: 1.2}`), between no weighting and fully balanced.

Features kept: in all three runs with selection, tuning chose `min_votes = 1`, which keeps 6 of 16: `age`, `juv_fel_count`, `juv_misd_count`, `priors_count`, `age_cat_0`, `age_cat_1`. `sex`, `c_charge_degree` and the missingness flags were dropped. Without selection XGBoost scored +0.005 ROC AUC (better in 4/5 folds), but the corrected paired t-test gives p = 0.25, so the difference is not significant. The optimism check is ~0 for every run.

The fairness numbers follow the same pattern as the binary task: people who are not truly High are predicted High about twice as often if they are African-American, and class weighting (more High predictions) raises both rates.

### Reflection

The hardest assumptions to find were the ones that did not crash: the target encoder with `target_type="binary"` and the `[:, 1]` probabilities ran without any error on three classes and just produced wrong numbers. I only found them by checking how many columns came out. The crashes (XGBoost labels, liblinear) were easy in comparison, because the error pointed straight at the problem. Tuning XGBoost got ROC AUC and accuracy above the targets, and class weights got macro F1 above it, but no single run did all three: reaching them together would need weighting somewhere in between. Medium is the hardest class (recall 0.22 without weights): `score_text` is cut from `decile_score` (Low 1–4, Medium 5–7, High 8–10), so Medium is the middle band whose people look like their neighbours on both sides, and with only 27% of the people an unweighted model gains accuracy by predicting Low instead. Most true Medium people are predicted Low.



Week 10:

Changes: the numeric imputer is now a setting (`preprocessing.imputation.numeric_strategy` in `config.yaml`: `median`, `mean`, `knn`, `iterative` (MICE, one completed dataset) or `random_forest` (missForest idea)), and numeric columns are now scaled first and then imputed, so KNN measures distances on one scale. The imputer is shown in the printout, in `runs.csv` and in the report header. At the end of every run `main.py` saves the final fitted pipeline to `models/model.joblib`, and the new `predict.py` uses it to predict a new CSV without training.

### Missing values

Imputer comparison: XGBoost with the default hyperparameters (tuning off), feature selection on, same 5 folds. Corrected paired t-test of each imputer against median (`corrected_paired_test()`, test/train ratio 1/4):

| Imputer | ROC AUC (CV) | Difference vs median | Folds better than median | p-value |
|---|---|---|---|---|
| median | 0.721 ± 0.013 | — | — | — |
| knn | 0.717 ± 0.013 | -0.004 | 0/5 | 0.06 |
| iterative (MICE) | 0.721 ± 0.014 | +0.000 | 2/5 | 0.95 |
| random_forest | 0.721 ± 0.013 | +0.000 | 2/5 | 0.82 |

I keep the median: no imputer is significantly better (MICE and missForest are +0.000, KNN is worse in every fold, p = 0.06), and the median is the simplest and fastest. The model-based imputers cannot help much here because the numeric imputer only sees the five numeric columns, which say little about each other, and `priors_count` (the column with the most gaps) is not predicted well by any of them. The median run gives exactly the same score as week 8 (0.721), so moving the scaler before the imputer did not change the results. With tuning on (30 trials, nested CV), the final XGBoost with the median imputer gets 0.725 ± 0.012 ROC AUC, the same as in week 8.

### Predicting new data

```
python main.py                                                   # train, evaluate, save models/model.joblib
python predict.py data/compas_new_people.csv predictions.csv     # predict new people, no training
```

`predict.py` cleans the new file with the same rules as the training data, but does not drop duplicates, so every input row gets a prediction (20 rows in, 20 rows out, same order). `predictions.csv` has one row per person with `id`, `probability` (probability of reoffending within two years) and `prediction` (1 if the probability is ≥ 0.5, else 0). With the tuned model, 6 of the 20 new people are predicted to reoffend. The messy rows work as expected: the `"?"` in `priors_count` (row 3) and the missing age (row 7) are filled by the saved imputer, the unseen charge degree `"X"` (row 11) does not crash the encoders, and the duplicate person (rows 14 and 15) gets the same prediction twice (0.490).


Week 11:

Changes: new `AnomalyScore` step (`src/preprocessing.py`) that appends one column, `anomaly_score`, saying how unusual each person is compared with the training rows. `method` is `isolation_forest` (the theory's s(x)) or `lof` (Local Outlier Factor, `novelty=True` so new people can be scored). It sits inside the Pipeline right after the preprocessor and before feature selection, so it is re-fitted on the training rows of each fold and selection can keep or drop the score. It is switched on in the new `anomaly` section of `config.yaml` (`method: "none"` by default; `n_neighbors: 20` for LOF, larger than the largest group of 14 identical people). The method is shown in the printout, in `runs.csv` and in the scoreboard. `predict.py` did not change: the saved Pipeline contains the fitted detector, and it still returns 20 rows for `data/compas_new_people.csv`.

### Outliers

**My guess (before running):** going by the theory, I expected the anomaly score to help a little: people with extreme priors counts or juvenile records seem more likely to reoffend, so "how unusual" should carry some signal about reoffending.

**Do the unusual people reoffend more?** Share of people who reoffend among the most unusual ones. "Out-of-fold" means the detector was fitted on the training rows of each fold and scored that fold's validation rows, as in the pipeline:

| Detector | Top 5% (n = 289) | Top 1% (n = 58) | Everyone else (top 5% left out) | Rank correlation with `two_year_recid` |
|---|---|---|---|---|
| Isolation Forest | 0.59 | 0.83 | 0.44 | +0.06 |
| LOF (k = 20) | 0.57 | 0.53 | 0.45 | +0.07 |

The overall rate is 0.45. So yes, the most unusual people reoffend more, and the top 1% of Isolation Forest very clearly (0.83). But it only holds at the very end of the tail: by score decile, the rate is flat at about 0.40–0.49 for the first nine deciles and only rises in the last one (0.56 for Isolation Forest, 0.54 for LOF). The two detectors flag different people. Isolation Forest's top 5% have many priors (median 6 vs 1 for the rest), which is the strongest predictor we already have. LOF's top 5% are young (median 24 vs 32) with few priors (1).

**Runs** (XGBoost, default hyperparameters, tuning off, same 5 folds). Corrected paired t-test of each detector against `none` (test/train ratio 1/4):

| Feature selection | Anomaly | ROC AUC (CV) | Difference vs none | Folds better than none | p-value | Train-validation gap |
|---|---|---|---|---|---|---|
| on (min_votes 2) | none | 0.721 ± 0.013 | — | — | — | +0.027 |
| on (min_votes 2) | isolation_forest | 0.714 ± 0.013 | -0.007 | 1/5 | 0.27 | +0.034 |
| on (min_votes 2) | lof | 0.715 ± 0.013 | -0.006 | 0/5 | 0.08 | +0.036 |
| off | none | 0.724 ± 0.017 | — | — | — | +0.034 |
| off | isolation_forest | 0.720 ± 0.015 | -0.004 | 1/5 | 0.29 | +0.035 |
| off | lof | 0.719 ± 0.018 | -0.005 | 0/5 | 0.02 | +0.040 |

With selection on, `VoteSelector` kept `anomaly_score` in all 5 folds, with 2 of the 3 votes, together with `age` and `priors_count`. In the final refit on all development rows it was just dropped, which is why the "Features kept" line shows only `age` and `priors_count`. I also ran without feature selection, so the model always sees the score.

**Did it help? No.** The anomaly score is slightly worse than no score in all four comparisons (-0.004 to -0.007 ROC AUC, better than `none` in at most 1 of 5 folds). Most of the differences are not significant; LOF without selection is (p = 0.02). The train-validation gap grows with the score (+0.027 → +0.034/+0.036 with selection), so the model overfits the extra column. I keep `method: "none"`, and the final model stays the tuned XGBoost from week 10.

Why not: the score is computed only from the same features the model already has, so it adds no new information, only a different summary of it. Isolation Forest's high scores mostly mean "many priors", which XGBoost already splits on directly. And the link with reoffending is only in the top few percent (rank correlation +0.06/+0.07): for 90% of the people the score says nothing about the target. A tree model can find rare combinations of age and priors by itself, so a noisy extra column mostly gives it something to overfit. As in section 2 of the lab, the unusual people are real people (often many priors or long juvenile records), not errors, so dropping them would not make sense either.

**Was my guess right? Only half.** The first part was right: the most unusual people do reoffend more (0.59 vs 0.44 for the Isolation Forest top 5%, 0.83 for the top 1%), and Isolation Forest's top people are exactly the ones with many priors. But the score did not help the model, it made it slightly worse. I had not thought about the score being computed from the same columns the model already uses: the people with extreme priors are already easy for XGBoost to find through `priors_count` itself, so the score only repeats that information, for very few people, and adds noise for everyone else.

Commands used:

```
python main.py      # anomaly.method none / isolation_forest / lof, tuning.enabled: false,
                    # once with feature_selection.enabled true and once false
python predict.py data/compas_new_people.csv predictions.csv   # still 20 rows
```


Week 12:

Changes: new `src/explain.py` with global and local explanations of the final model: permutation importance (drop in ROC AUC when one original column is shuffled, on the validation rows of each fold, so it is not measuring what the model memorised), SHAP (TreeExplainer, in probability units, base value = average over 100 background rows) and LIME (a weighted linear model around one person, in the original columns). `main.py` calls `explain_global` and `explain_rows` after the final refit when the new `explain` section of `config.yaml` is enabled, adds the results to the report and saves every plot in `results/explain_<run>/`. The explanations are for the probability of class 1, so `main.py` skips them for a target with more than 2 classes (`config_multiclass.yaml` has no `explain` section). `shap`, `lime` and `matplotlib` were added to `requirements.txt`. `predict.py` did not change and still gives the same 20 predictions (6 reoffend).

### Explanations

Final model: the tuned XGBoost (nested CV ROC AUC 0.725 ± 0.012, the same as weeks 10 and 11). Tuning chose `min_votes = 1`, but in the final refit `VoteSelector` keeps only `age` and `priors_count`, so the model receives **only those 2 features**. Permutation importance and LIME still list all 10 original columns (the dropped ones at about 0); SHAP can only show the 2 the model sees.

**The 3 most important features**

| Rank | Permutation importance (drop in ROC AUC, mean ± std over 5 folds) | mean \|SHAP\| (change in probability, 1000 rows) |
|---|---|---|
| 1 | `priors_count` 0.158 ± 0.011 | `priors_count` 0.144 |
| 2 | `age` 0.066 ± 0.029 | `age` 0.102 |
| 3 | `age_cat` 0.007 ± 0.006 | — (the model only receives 2 features) |
| rest | 0.000 for the other 7 columns | — |

![Both rankings](images/week12/rankings.png)

**Same order? Yes for the top 2, and there is no SHAP number 3.** Both methods put `priors_count` first and `age` second. The difference is in the size of the gap: by permutation importance `priors_count` is 2.4× as important as `age`, by SHAP only 1.4×. They answer different questions. SHAP measures how much a feature *moves the predictions*, and `age` moves them a lot for the youngest people (up to +0.49 in the beeswarm). Permutation importance measures how much the feature helps the model *rank people correctly* on unseen rows, and `age`'s value there also varies a lot between folds (± 0.029), so 0.066 is not precise. `age_cat` gets a small permutation importance even though the final model never sees it: permutation importance refits the whole pipeline in each fold, and with `min_votes = 1` the selection in some folds also kept `age_cat`. Its 0.007 ± 0.006 is within noise of 0.

To get a real top 3, I also ran the pipeline with **feature selection off** (default hyperparameters, tuning off; ROC AUC 0.724 ± 0.017 vs 0.721 ± 0.013 with selection, the same within noise). Then both methods agree on the same top 3, in the same order: `priors_count` (0.146 / 0.140), `age` (0.046 / 0.062) and `age_cat` (0.018 / 0.055). The two age columns show the "correlated features share the credit" trap: by permutation, `age_cat` is worth less than half of `age`, because when one is shuffled the model still has the other. SHAP splits the credit for "young" between them almost evenly (0.062 vs 0.055). For person 9783 it even gives more of it to `age_cat` (+0.103) than to `age` (+0.044). So without selection the model spreads "age" over two columns, and with selection it uses just one, with the same score.

**Directions** (beeswarm): more priors always raise the probability (no priors about −0.17, many priors up to +0.48), and being older always lowers it (the youngest people up to +0.49, the oldest down to −0.25). Both make sense and match what we saw in earlier weeks.

![SHAP beeswarm](images/week12/shap_beeswarm.png)

**Two people in plain words**

*Person 9783, high probability (0.75).* A 23-year-old (sex: Male) with 6 prior offences, charged with a felony (reoffended within two years).
- **SHAP:** the average person has a probability of 0.46. The 6 priors raise it by 0.19 and the age (23) by 0.10, which gives 0.75. Nothing else is used.
- **LIME:** "more than 4 priors" +0.37 and "25 or younger" +0.23. The other three rules are about 0 (±0.02).
- **Do they agree?** Yes: the same two reasons, in the same order and direction. LIME's weights are about twice as large because LIME compares this person with fake people who *don't* satisfy the rule (people with 4 or fewer priors, people over 25), not with the average person as SHAP does.
- **Trust LIME?** Mostly. Its fidelity R² is 0.74, so its linear model describes the pipeline well around this person. But its own prediction (0.88) is 0.13 above the real probability (0.75), so the sizes of the weights are rough. The reasons are reliable.

*Person 2656, low probability (0.19).* A 58-year-old (sex: Male) with 1 prior offence, charged with a felony (did not reoffend).
- **SHAP:** from the average 0.46, the age (58) lowers the probability by 0.17 and having only 1 prior by 0.10, which gives 0.19.
- **LIME:** "older than 42" −0.19 and "1–2 priors" −0.16. The rest is about 0.
- **Do they agree?** Yes: the same two reasons, in the same direction. Here the weights are also of similar size.
- **Trust LIME?** No. Its fidelity R² is only 0.26 (below 0.3), so its linear model is a poor fit around this person, even though its prediction (0.20) happens to be close to the real one. I would explain this prediction with SHAP, which is exact for tree models, and use LIME only as a sanity check that the reasons look the same.

![Person 9783](images/week12/person_9783.png)
![Person 2656](images/week12/person_2656.png)

**Summary.** The final model is easy to explain because it only uses 2 features: more priors raise the risk and being older lowers it. SHAP and LIME agree on both people. LIME is only trustworthy for the high-probability person. The run without feature selection, which sees all 10 features, scores the same and adds `age_cat` as a third feature, but that is the same information as `age`. Race is not a feature, but as in the fairness section of weeks 7–8, `age` and `priors_count` can carry it, so the fact that the model only uses those two does not make it fair by itself.


