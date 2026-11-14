"""
Evaluation on the development set: stratified k-fold cross-validation of the whole pipeline
on several metrics, out-of-fold probabilities and reports, a fairness check and a paired
comparison of two models. The locked test set is never used here.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import classification_report, confusion_matrix, fbeta_score, get_scorer, make_scorer
from sklearn.model_selection import cross_validate


def build_scorers(metrics: list) -> dict:
    """
    {name: scorer} for scikit-learn metric names (`accuracy`, `roc_auc`, ...), plus `fbeta_<beta>`
    (e.g. `fbeta_2`: recall weighted twice as much as precision).
    """
    scorers = {}
    for name in metrics:
        if name.startswith("fbeta_"):
            scorers[name] = make_scorer(fbeta_score, beta=float(name.split("_", 1)[1]), zero_division=0)
        else:
            scorers[name] = get_scorer(name)
    return scorers


def cross_validate_pipeline(pipeline, X, y, cv, scorers: dict, selection_metric: str, n_jobs: int = 1):
    """
    Fits a fresh copy of `pipeline` (preprocessing included) on each fold's training part and
    scores it on that fold's validation part, on every metric in `scorers`.

    Returns (fold_scores, oof_proba):
      - fold_scores: one row per fold with the validation score of every metric, plus the
        train score and train-validation gap of `selection_metric`;
      - oof_proba: out-of-fold class probabilities, one row per row of X and one column per
        class (in the order of the models' `classes_`: sorted labels), from the fold model
        that did not train on that row. Binary: column 1 is the positive class. `cv` must be
        a partition (each row validated exactly once).
    """
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=scorers, return_train_score=True,
                            return_estimator=True, return_indices=True, n_jobs=n_jobs)
    fold_scores = pd.DataFrame({"fold": range(1, cv.get_n_splits() + 1)})
    fold_scores["train"] = scores[f"train_{selection_metric}"]
    fold_scores["validation"] = scores[f"test_{selection_metric}"]
    fold_scores["gap"] = fold_scores["train"] - fold_scores["validation"]
    for name in scorers:
        fold_scores[name] = scores[f"test_{name}"]

    oof_proba = np.empty((len(X), y.nunique()))
    for model, val_idx in zip(scores["estimator"], scores["indices"]["test"]):
        oof_proba[val_idx] = model.predict_proba(X.iloc[val_idx])
    return fold_scores, oof_proba


def cv_report(fold_scores: pd.DataFrame, metrics: list, selection_metric: str, title: str) -> str:
    """Per-fold table and the mean and std of every metric, as text."""
    lines = [
        f"{title} ({len(fold_scores)} stratified folds, selection metric: {selection_metric})",
        "",
        fold_scores.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        fold_scores[metrics].agg(["mean", "std"]).T.to_string(float_format=lambda v: f"{v:.3f}"),
        f"\n{selection_metric}: train-validation gap mean = {fold_scores['gap'].mean():+.3f}",
    ]
    return "\n".join(lines)


def corrected_paired_test(scores_a, scores_b, test_train_ratio: float) -> dict:
    """
    Corrected paired t-test (Nadeau & Bengio, 2003) for two models scored on the same CV folds.
    Folds share most of their training rows, so their scores are correlated and the plain
    t-test is overconfident; the variance of the differences is inflated by `test_train_ratio`
    (validation rows / training rows per fold: 1 / (k - 1) for k-fold).

    Returns the mean difference (a - b), the folds where a scores higher, t and the two-sided
    p-value.
    """
    diff = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    k = len(diff)
    se = np.sqrt((1 / k + test_train_ratio) * diff.var(ddof=1))
    t = float(diff.mean() / se) if se > 0 else 0.0
    p_value = float(2 * stats.t.sf(abs(t), df=k - 1))
    return {"mean_diff": float(diff.mean()), "wins": f"{int((diff > 0).sum())}/{k}", "t": t, "p_value": p_value}


def predict_from_proba(proba, threshold: float = 0.5) -> np.ndarray:
    """
    Predicted class *index* (column of `proba`) per row. Two classes: column 1 >= `threshold`
    (a threshold you can move). More classes: the class with the highest probability (argmax).
    """
    proba = np.asarray(proba)
    if proba.shape[1] == 2:
        return (proba[:, 1] >= threshold).astype(int)
    return proba.argmax(axis=1)


def _classes_and_names(y_true, class_names=None):
    """
    The sorted labels (= the models' `classes_`, so column i of the probabilities is
    classes[i]) and a display name for each (`class_names`, aligned with them, or the labels).
    """
    classes = np.sort(pd.unique(pd.Series(y_true)))
    names = list(class_names) if class_names is not None else list(classes)
    if len(names) != len(classes):
        raise ValueError(f"{len(names)} class names for {len(classes)} classes in the target")
    return classes, names


def oof_classification_report(y_true, oof_proba, class_names=None, threshold: float = 0.5) -> str:
    """
    Confusion matrix (k x k) and classification report of the out-of-fold predictions, as
    text. `oof_proba` has one column per class; see `predict_from_proba` for the rule.
    """
    classes, names = _classes_and_names(y_true, class_names)
    y_pred = classes[predict_from_proba(oof_proba, threshold)]
    labels = [str(n) for n in names]
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=classes),
                      index=[f"true {n}" for n in labels], columns=[f"predicted {n}" for n in labels])
    rule = f"threshold {threshold}" if len(classes) == 2 else "predicted class = highest probability"
    return (f"Out-of-fold predictions, development set ({rule}):\n\n{cm.to_string()}\n\n"
            f"{classification_report(y_true, y_pred, labels=classes, target_names=labels, zero_division=0)}")


def fairness_report(y_true, oof_proba, extras: pd.DataFrame, sensitive_attr: str = "race",
                    class_names=None, positive_class=None, compare_compas: bool = True,
                    threshold: float = 0.5) -> str:
    """
    False positive rate per group of `sensitive_attr`: the share of people whose true class
    is NOT `positive_class` but who were predicted `positive_class` (binary COMPAS: did not
    reoffend, but were predicted to; three classes: e.g. not truly High, but predicted High).
    `positive_class` is a name from `class_names`; by default the last class.

    With `compare_compas` (and `score_text` in `extras`), COMPAS's own score is reported on
    the same rows, "anything other than Low" counting as flagged. Turn it off when
    `score_text` is the target itself. Rows with an unknown group are reported as "unknown".
    A simple check, not a full audit.
    """
    classes, names = _classes_and_names(y_true, class_names)
    if positive_class is None:
        positive_class = names[-1]
    if positive_class not in names:
        raise ValueError(f"positive class {positive_class!r} is not one of the classes {names}")
    positive = classes[names.index(positive_class)]

    df = extras.copy()
    df[sensitive_attr] = df[sensitive_attr].astype(object).fillna("unknown")
    df["y_true"] = pd.Series(y_true).values
    df["flag_model"] = classes[predict_from_proba(oof_proba, threshold)] == positive
    predictions = [("Our model", "flag_model")]
    if compare_compas and "score_text" in df.columns:
        df["flag_compas"] = df["score_text"] != "Low"
        predictions.append(("COMPAS's own score", "flag_compas"))

    lines = [
        f"False positive rate by {sensitive_attr} (development set, out-of-fold)",
        f"(share of people whose true class is NOT {positive_class}, but who were predicted {positive_class})",
        "",
    ]
    for label, col in predictions:
        lines.append(f"  {label}:")
        for group, g in df.groupby(sensitive_attr):
            negatives = g[g["y_true"] != positive]
            if len(negatives) == 0:
                continue
            fpr = negatives[col].mean()
            lines.append(f"    {group:<20s} FPR = {fpr:.2f}  (n={len(negatives)})")
        lines.append("")
    return "\n".join(lines)