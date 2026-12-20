"""
Set threshold to achieve a given precision, then see what corresponding recall and F1 are for each precision.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, precision_score, recall_score, f1_score

PRED_DIR = Path("results/predictions")
MODELS = ["lr_baseline", "lr_enhanced", "hgb_base", "hgb_enh"]
PRECISION_TARGETS = [0.20, 0.25, 0.30, 0.35, 0.40]   # precision targets

def choose_threshold(y_true, p_error, target=None):
    """Choose a decision threshold on the dev set.

    Args:
        y_true: array of true labels, 1 if the learner got the token wrong, 0 if right.
        p_error: array of the model's predicted probabilities that each token is wrong.
        target: precision target, e.g. 0.30. If None, maximize F1 instead.

    Returns:
        The threshold: flag a token as an error when p_error >= threshold.
        With a target, it's the threshold with the highest recall among those
        whose precision is at least the target. NaN if no threshold reaches it.
    """
    prec, rec, thr = precision_recall_curve(y_true, p_error)
    pr_curve = pd.DataFrame({"threshold": thr, "precision": prec[:-1], "recall": rec[:-1]})

    if target is None:
        pr_curve["f1"] = 2 * pr_curve['precision'] * pr_curve['recall'] / (pr_curve['precision'] + pr_curve['recall'])
        ind_max = pr_curve['f1'].idxmax()
        return pr_curve.loc[ind_max]["threshold"]

    ok = pr_curve[pr_curve['precision'] >= target]
    # added condition to avoid div by 0
    n_errors = y_true.sum()                       

    if ok.empty:
        return np.nan
    ind_max = ok['recall'].idxmax()
    return ok.loc[ind_max]["threshold"]

def test_scores(y_true, p_error, threshold):
    """Score test-set predictions at one fixed threshold.

    Args:
        y_true: true labels, one per test token attempt (1 = wrong, 0 = right).
        p_error: predicted probability that the learner got each token wrong, same length and order as y_true.
        threshold: a single number between 0 and 1, chosen on dev. Tokens with p_error >= threshold are predicted wrong.

    Returns:
        precision,
        recall,
        f1, 
        share_predicted_wrong: fraction of all test tokens predicted wrong.
    """
    y_pred = p_error >= threshold    # True = model predicts the learner got the token wrong
    return (precision_score(y_true, y_pred),
            recall_score(y_true, y_pred),
            f1_score(y_true, y_pred),
            y_pred.mean()
    )

# for various values of precision, compute corresponding recall
# do this for each model, base and enhanced
rows = []
for model in MODELS:
    dev = pd.read_parquet(PRED_DIR / f"{model}_dev.parquet")
    test = pd.read_parquet(PRED_DIR / f"{model}_test.parquet")

    for precision_target in PRECISION_TARGETS + [None]:
        rule = "F1-max" if precision_target is None else f"precision >= {precision_target:.2f}"
        threshold = choose_threshold(dev['token_wrong'], dev['p'], precision_target)
        if np.isnan(threshold):      # target unreachable on dev
            rows.append({"model": model, "rule": rule})
            continue
        precision, recall, f1, share_predicted_wrong = test_scores(test.token_wrong, test.p, threshold)
        rows.append({"model": model, "rule": rule, "threshold": threshold,
                     "test_precision": precision, "test_recall": recall,
                     "test_f1": f1, "share_predicted_wrong": share_predicted_wrong})

results = pd.DataFrame(rows)
results.to_csv("results/threshold_sweep.csv", index=False)
print(results.round(3).to_string(index=False))

# --- Side-by-side comparison: base vs. enhanced, for each model type and rule ---

# Which model type and feature set each model name refers to
model_info = {
    "lr_baseline": ("logistic", "base"),
    "lr_enhanced": ("logistic", "enhanced"),
    "hgb_base":    ("hgb", "base"),
    "hgb_enh":     ("hgb", "enhanced"),
}
results["model_type"] = results["model"].map(lambda name: model_info[name][0])
results["features"]   = results["model"].map(lambda name: model_info[name][1])

# One row per (model type, rule); one column per (metric, feature set)
comparison = results.pivot(index=["model_type", "rule"], columns="features",
                           values=["test_recall", "test_f1"])

# Flatten the two-level column names, e.g. ("test_recall", "base") -> "base_recall"
comparison.columns = [f"{features}_{metric.removeprefix('test_')}"
                      for metric, features in comparison.columns]
comparison = comparison[["base_recall", "enhanced_recall", "base_f1", "enhanced_f1"]]
comparison["recall_ratio"] = comparison["enhanced_recall"] / comparison["base_recall"]

comparison.round(3).to_csv("results/threshold_comparison.csv")
print(comparison.round(3).to_string())
