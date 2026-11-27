"""
Router: which queries are worth an LLM call. Stage 4 of the pipeline (run by pipeline/run_pipeline.sh).
Thesis: Section 5.4 (5.4.1 two routers, 5.4.2 features and model, 5.4.3 training data, 5.4.4 threshold).

A logistic regression predicts, for every query, "the pipeline's current answer is wrong"; the LLM is then called
only on the queries whose score reaches the threshold of their side. Two routers, one per side:
  accepted side  wrong = a matchable query with a wrong top-1, or an accepted dangling query
  rejected side  wrong = a rejected matchable query

Each router reads the eight features of `features()`, is fitted on valid half 2 (the file written by
stage3_fusion.py --save-queries-valid) and scores every test query. The threshold of each side is the score at
which `coverage` (90%) of that side's wrong answers are met on validation, using out-of-fold scores (5
stratified parts, each scored by a router fitted on the other 4). Test labels are never read.

Usage (run_pipeline.sh passes all of these):
    python3 stage4_router.py --queries=<queries_fold<N>.npz> --valid=<queries_valid_fold<N>.npz> --coverage=0.9
Output: router_fold<N>[_poolfull].npz next to the test file (router score and side of every test query, and the
two thresholds), read by stage5_6_llm.py.
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SIDES = ("accepted", "rejected")


def features(z):
    """The eight router features of thesis 5.4.2, all computable without knowing whether the answer is right.
    `z` is a query file of stage3_fusion.py; `shortlist_sim` holds the fused similarities of the top-25."""
    s = z["shortlist_sim"]
    top1 = s[:, 0]
    return np.column_stack([
        z["p_model1"],                      # ContrastEA's reject score p^ce
        z["p_model2"],                      # SE-GNN's reject score p^sg
        z["p_fused"],                       # the fusion's reject score p^F
        z["margin"],                        # s1 - s2
        top1,                               # the level s1
        top1 - s[:, 1:].mean(axis=1),       # the stand-out: s1 minus the mean of s2..s25
        np.log1p(z["degree"]),              # log(1 + degree)
        np.nan_to_num(z["alpha"], nan=0.5),  # the gate weight a_i (0.5 for the mechanisms without one)
    ])


def side_view(z, side):
    """(features, label, mask) of one side; label 1 = the current answer is wrong (thesis 5.4.1)."""
    acc, dang, cor = z["accepted"], z["is_dangling"], z["correct"]
    mask = acc if side == "accepted" else ~acc
    wrong = (acc & ~cor) if side == "accepted" else (~acc & ~dang)
    return features(z)[mask], wrong[mask], mask


def fit_predict(Xtr, ytr, Xte):
    """Standardise on the training rows, fit scikit-learn's logistic regression with its default settings,
    return the probability of class 1 on Xte."""
    scaler = StandardScaler().fit(Xtr)
    model = LogisticRegression(max_iter=2000).fit(scaler.transform(Xtr), ytr)
    return model.predict_proba(scaler.transform(Xte))[:, 1]


def out_of_fold(X, y, splits=5, seed=0):
    """Score every validation row with a router that has not seen it (`splits` stratified parts)."""
    p = np.zeros(len(y))
    for tr, te in StratifiedKFold(splits, shuffle=True, random_state=seed).split(X, y):
        p[te] = fit_predict(X[tr], y[tr], X[te])
    return p


def threshold(p, weight, share):
    """Score of the last query included when the highest-scored queries are taken until `share` of the total
    `weight` is reached (weight = the labels, so `share` of the wrong answers)."""
    order = np.argsort(-p)
    got = np.cumsum(weight[order])
    c = int(np.searchsorted(got, share * got[-1])) + 1
    return p[order][min(c, len(p)) - 1]


if __name__ == "__main__":
    flags = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    if "queries" not in flags or "valid" not in flags:
        raise SystemExit(__doc__)
    te_path = Path(flags["queries"])
    coverage = float(flags.get("coverage", 0.9))
    tr, te = np.load(flags["valid"]), np.load(te_path)
    fold, n_q = int(te["fold"]), len(te["accepted"])

    score = np.full(n_q, np.nan, dtype=np.float32)
    side_of = np.empty(n_q, dtype="<U8")
    thr = {}
    print(f"=== Router, fold {fold}: fitted on valid half 2, threshold at {100 * coverage:.0f}% coverage ===")
    for side in SIDES:
        Xtr, ytr, _ = side_view(tr, side)
        Xte, _, mask = side_view(te, side)
        p = fit_predict(Xtr, ytr, Xte)
        thr[side] = float(threshold(out_of_fold(Xtr, ytr), ytr.astype(float), coverage))
        score[mask], side_of[mask] = p, side
        print(f"  {side:<9} valid {len(ytr)} queries ({int(ytr.sum())} wrong), threshold {thr[side]:.4f}; "
              f"test {int(mask.sum())} queries, {int((p >= thr[side]).sum())} sent to the LLM")

    # keep the pool suffix of the test file name (run_pipeline.sh reads router_fold<N>_poolfull.npz)
    ps = "_poolfull" if "_poolfull" in te_path.name else ""
    out = te_path.with_name(f"router_fold{fold}{ps}.npz")
    np.savez_compressed(out, router_score=score, side=side_of, fold=fold, coverage=coverage,
                        thr_accepted=thr["accepted"], thr_rejected=thr["rejected"])
    print(f"  written: {out}")
