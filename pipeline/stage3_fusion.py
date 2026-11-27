"""
Fusion and dangling detection: Stage 3 of the pipeline (run by pipeline/run_pipeline.sh).
Thesis: Section 5.3 (5.3.1 ranking, 5.3.2 detection, 5.3.3 selection); the query lists of a split 6.1-6.2,
the metrics 6.3.

Model1 is ContrastEA (names), model2 SE-GNN (structure). The script reads the embeddings the two models saved
(URI -> vector), builds their similarity matrices on the same queries and candidates (query_set below, thesis
Section 6.2), and combines them in two steps.

RANKING, four mechanisms (5.3.1):
  fixed-alpha   sim = a * s1 + (1 - a) * s2, one global a
  rrf           reciprocal rank fusion, 1 / (k + rank1) + 1 / (k + rank2): positions only, no score scales
  conf-gate     per-query a_i = sigmoid(tau * (z1_i - z2_i)), z = within-split z-score of each model's
                top1 - top2 margin (relative confidence)
  learned-gate  a small feed-forward network predicts, per query, which model to trust, from confidence and
                structural features (FEATURE_NAMES); its output is the per-query a. Label: for a matchable
                query, "did model1 rank the gold better than model2"

DETECTION, three detectors and a control (5.3.2), all with the self-calibrating margin rule (reject when the
score is at or above its mean over the evaluated queries):
  fixed           the control: model1's own detector, the same decisions whatever the ranking
  fused           the margin detector on the fused scores
  override        reject only when model1's detector and the fused detector both reject
  override-tuned  override with its two thresholds scaled by multipliers tuned on validation half 1
The control is part of the selection matrix like the other three.

PROTOCOL (5.3.3; no parameter and no choice is read off test):
  valid half 1  fits each mechanism's parameters (alpha grid, RRF k, tau, the gate's weights) and the
                multipliers of override-tuned, separately per mechanism
  valid half 2  picks the (mechanism, detector) pair jointly, over the 4 x 4 grid, by alignment F1
  test          the selected pair, reported once

For the next stages it writes every test query (--save-queries) and every valid half-2 query
(--save-queries-valid): outcome, top-k shortlist, gold rank and the per-query signals the router is fitted on.

Usage (run_pipeline.sh passes all of these):
    python3 stage3_fusion.py --dataset=<name> --fold=N --model1=<ce.npz> --model2=<segnn.npz>
        --topk=25 --save-queries=<test.npz> --save-queries-valid=<valid.npz>
    Optional: --model1-name / --model2-name (labels in the log and the output files), --alphas, --rrf-ks,
    --taus, --override-mults (grids), --gate-epochs=300, --gate-lr=0.01, --chunk=512
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------- query and candidate lists of a split ----
# Thesis: Section 6.1 (fold folder), Section 6.2 (queries and candidate pool).
# ContrastEA and SE-GNN index entities differently; the fusion combines their similarity matrices only if both
# score the same queries against the same candidates in the same order. The lists are read from the dataset's own
# files (`<fold>/{train,valid,test}_links`, `dangling_split/{valid,test}_{1,2}`, `rel_triples_{1,2}`), never
# from a model's data object. Side 1 is column 1 of the links (EN in the own datasets, ZH in the twin).
#
#     queries = [matchable side-1 URIs, in link order] + [dangling side-1 URIs]
#     targets = [matchable side-2 URIs, in the SAME link order] + [dangling side-2 URIs] + [other candidates]
#
# so the gold target of matchable query `i` is target `i`, and any query at index >= n_matchable is dangling
# (label 1, no gold target exists). Candidate pool (the protocol of the DBP2.0 reference code): every side-2
# entity (relation-triple heads and tails, link targets, dangling) except the targets of the links the model has
# seen: on test the train and valid targets, on valid the train targets.


def resolve_fold_dir_name(dataset_dir: Path) -> str:
    """Name of the one `*_5fold` directory under `dataset_dir`. Raises if there is none or more than one."""
    dataset_dir = Path(dataset_dir)
    matches = sorted(p.name for p in dataset_dir.glob("*_5fold") if p.is_dir())
    if not matches:
        raise FileNotFoundError(f"No *_5fold directory found under {dataset_dir}")
    if len(matches) > 1:
        raise FileNotFoundError(f"Multiple *_5fold directories found under {dataset_dir}: {matches}")
    return matches[0]


def _read_links(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return [(row[0], row[1]) for row in csv.reader(f, delimiter="\t")]


def _read_uri_list(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def _dangling_by_side(dataset_dir: Path, split: str):
    """(side-1 dangling, side-2 dangling) of one split ("train", "valid" or "test")."""
    dangling_dir = dataset_dir / "dangling_split"
    return _read_uri_list(dangling_dir / f"{split}_1"), _read_uri_list(dangling_dir / f"{split}_2")


def _domain(uri):
    return uri.split("/resource/")[0]


def _side2_entities(dataset_dir: Path, fold_dir: Path, side2_uri):
    """Every side-2 entity, in file order: the heads/tails of whichever rel_triples file is side 2 (matched by URI
    domain), then every side-2 link target and dangling entity (those with no relation triple are added only
    here). The reference's `kg2.entities_set`."""
    want = _domain(side2_uri)
    out = []
    for name in ("rel_triples_1", "rel_triples_2"):
        with open(dataset_dir / name, "r", encoding="utf-8") as f:
            rows = [row for row in csv.reader(f, delimiter="\t") if len(row) >= 3]
        if rows and _domain(rows[0][0]) == want:
            for h, r, t in (row[:3] for row in rows):
                out += [h, t]
            break
    else:
        raise ValueError(f"no rel_triples file in {dataset_dir} has side-2 domain {want}")
    for s in ("train", "valid", "test"):
        out += [u2 for u1, u2 in _read_links(fold_dir / f"{s}_links")]
        out += _dangling_by_side(dataset_dir, s)[1]
    return out


def _extra_candidates(dataset_dir: Path, fold_dir: Path, split: str, side2_uri):
    """Side-2 entities the pool adds to `split`'s own targets: all of side 2 minus the link targets the model has
    seen (train, plus valid when scoring test), as in the reference. Duplicates of `split`'s own targets are
    dropped by the caller."""
    seen_splits = ("train", "valid") if split == "test" else ("train",)
    seen = {u2 for s in seen_splits for u1, u2 in _read_links(fold_dir / f"{s}_links")}
    return [u for u in _side2_entities(dataset_dir, fold_dir, side2_uri) if u not in seen]


def query_set(dataset_dir: Path, fold_num: int, split: str):
    """(queries, targets, labels, n_matchable) of one split ("valid" or "test") of one fold.

    `labels[i]` is 0 for a matchable query (gold target at the same index in `targets`), 1 for a dangling one
    (no gold target)."""
    if split not in ("valid", "test"):
        raise ValueError(f"split must be 'valid' or 'test', got {split!r}")

    fold_dir = dataset_dir / resolve_fold_dir_name(dataset_dir) / str(fold_num)
    links = _read_links(fold_dir / f"{split}_links")
    dangling_1, dangling_2 = _dangling_by_side(dataset_dir, split)

    queries = [u1 for u1, u2 in links] + dangling_1
    targets = [u2 for u1, u2 in links] + dangling_2
    seen = set(targets)
    for uri in _extra_candidates(dataset_dir, fold_dir, split, links[0][1]):
        if uri not in seen:
            seen.add(uri)
            targets.append(uri)
    labels = [0] * len(links) + [1] * len(dangling_1)
    return queries, targets, labels, len(links)


def entity_degrees(dataset_dir: Path):
    """URI -> number of relation triples the entity appears in (either position), over both KGs: the degree
    feature of the learned gate of the fusion (Section 5.3.1) and of the router (Section 5.4.2). Read from the
    dataset files, so it needs no model and no training."""
    degrees = {}
    for name in ("rel_triples_1", "rel_triples_2"):
        with open(dataset_dir / name, "r", encoding="utf-8") as f:
            for row in csv.reader(f, delimiter="\t"):
                if len(row) < 3:
                    continue
                degrees[row[0]] = degrees.get(row[0], 0) + 1
                degrees[row[2]] = degrees.get(row[2], 0) + 1
    return degrees


# ------------------------------------------------------------------------------------------- metrics ----
# Thesis: Section 6.3. alignment_precision_recall_f1 is also used by stage5_6_llm.py and stage7_report.py.


def precision_recall_f1(y_true, y_pred):
    """Precision, recall and F1 of the reject decision, with dangling as the positive class
    (y_true: the query is dangling; y_pred: the query was rejected)."""
    y_true = y_true.astype(bool)
    y_pred = y_pred.astype(bool)
    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int(y_true.sum()) - tp
    tn = int((~y_true & ~y_pred).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def alignment_precision_recall_f1(n_correct, n_accepted_total, n_matchable_total):
    """Alignment precision, recall and F1 of DBP2.0 (Table 4), over matchable and dangling queries together.

    n_correct: matchable queries that were accepted and whose top-1 is the gold counterpart.
    n_accepted_total: every accepted query, matchable or dangling; an accepted dangling query lowers precision.
    n_matchable_total: every matchable query (the recall denominator); a rejected matchable query lowers recall.
    """
    precision = n_correct / n_accepted_total if n_accepted_total > 0 else 0.0
    recall = n_correct / n_matchable_total if n_matchable_total > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "n_correct": n_correct, "n_accepted_total": n_accepted_total, "n_matchable_total": n_matchable_total}


DEFAULT_ALPHAS = (0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
DEFAULT_RRF_KS = (1, 5, 10, 20, 60, 120)          # 60 is the original RRF paper's constant
DEFAULT_TAUS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
# multipliers on the two self-calibrated thresholds of `override` (thr = mean * mult), searched on valid half 1
# for model1's own score and the fused score; 1.0/1.0 is plain `override`.
DEFAULT_OVERRIDE_MULTS = (0.7, 0.85, 1.0, 1.15, 1.3, 1.5)

FEATURE_NAMES = ("m1_top1", "m1_margin", "m1_top1_minus_mean",
                 "m2_top1", "m2_margin", "m2_top1_minus_mean",
                 "log_degree")

TOP_K = (1, 5, 10, 50)


# ---------------------------------------------------------------- loading ----

def load_embeds(path, model_name):
    """URI -> row lookup from a `--save-embeds` npz."""
    z = np.load(path, allow_pickle=True)
    uris, embeds = [str(u) for u in z["uris"]], z["embeds"].astype(np.float32)
    if len(uris) != embeds.shape[0]:
        raise ValueError(f"{model_name}: {len(uris)} URIs but {embeds.shape[0]} embedding rows")
    return {u: embeds[i] for i, u in enumerate(uris)}, embeds.shape[1]


def sim_matrix_for(lookup, queries, targets, model_name):
    """Cosine similarity [n_queries, n_targets]. Both models L2-normalize their
    output, so a plain dot product is the cosine."""
    missing = [u for u in set(queries) | set(targets) if u not in lookup]
    if missing:
        raise KeyError(
            f"{len(missing)} URIs have no {model_name} embedding (e.g. {missing[:3]}): "
            f"the npz was probably saved for a different fold or dataset.")
    q = np.stack([lookup[u] for u in queries])
    t = np.stack([lookup[u] for u in targets])
    return (q @ t.T).astype(np.float32)


class Split:
    """One evaluation problem: both models' similarity matrices over the same
    query/target lists, the detector scores of model1, and the
    labels. Gold for matchable query `i` is target `i`; queries at index
    >= n_matchable are dangling and have no gold (see query_set)."""

    def __init__(self, sim1, sim2, labels, n_matchable, degrees_of_query, name):
        self.sim1, self.sim2 = sim1, sim2
        self.labels = np.asarray(labels)
        self.n_matchable = n_matchable
        self.n_queries = sim1.shape[0]
        self.degrees_of_query = np.asarray(degrees_of_query, dtype=np.float32)
        self.name = name
        # model1's margin-detector score: 1 - its best similarity (the `fixed` detector, and one half of
        # `override`).
        self.p_dangling = 1.0 - sim1.max(axis=1)
        # model2's own reject score, the analogue of the above. No detector uses it; it is saved as `p_model2`
        # for the router.
        self.p_dangling2 = 1.0 - sim2.max(axis=1)

    @property
    def n_dangling(self):
        return int(self.labels.sum())

    def trivial_baseline(self):
        """F1 of "reject everything", the bar reject F1 is read against."""
        p = self.n_dangling / self.n_queries
        return 2 * p / (1 + p)


def build_split(dataset_dir, fold_num, split_name, m1_lookup, m2_lookup, degrees):
    queries, targets, labels, n_matchable = query_set(dataset_dir, fold_num, split_name)
    return Split(sim_matrix_for(m1_lookup, queries, targets, "model1"),
                 sim_matrix_for(m2_lookup, queries, targets, "model2"),
                 labels, n_matchable,
                 [degrees.get(u, 0) for u in queries], split_name)


def halve_indices(n_matchable, n_queries, n_targets, which):
    """Which rows/columns of a Split each half keeps (the two validation halves of thesis 6.1): the matchable and
    dangling queries at even positions go to half 1, those at odd positions to half 2. Also used by
    `--save-queries-valid` to map the rows of half 2 back to URIs."""
    m_idx = np.arange(n_matchable)
    d_idx = np.arange(n_matchable, n_queries)
    m_keep = m_idx[::2] if which == 0 else m_idx[1::2]
    d_keep = d_idx[::2] if which == 0 else d_idx[1::2]
    q_keep = np.concatenate([m_keep, d_keep])
    # targets: the kept matchable ones (same order, so the gold stays on the diagonal), then every non-gold
    # target (columns n_matchable..n_targets: the side-2 dangling and the other candidates of the pool)
    t_keep = np.concatenate([m_keep, np.arange(n_matchable, n_targets)])
    return q_keep, t_keep, len(m_keep), len(d_keep)


def halve(split, which):
    """Split a Split in two by query, for the fit/select protocol. Matchable
    queries are halved together with THEIR OWN targets (so "gold of query i is
    target i" survives), while ALL dangling targets are kept in the candidate
    pool of both halves: they are distractors, and dropping half of them would make each half easier than the
    real problem."""
    q_keep, t_keep, n_m_keep, n_d_keep = halve_indices(
        split.n_matchable, split.n_queries, split.sim1.shape[1], which)
    m_keep = q_keep[:n_m_keep]
    d_keep = q_keep[n_m_keep:]

    return Split(split.sim1[np.ix_(q_keep, t_keep)],
                 split.sim2[np.ix_(q_keep, t_keep)],
                 [0] * len(m_keep) + [1] * len(d_keep),
                 len(m_keep),
                 split.degrees_of_query[q_keep],
                 f"{split.name}-h{which + 1}")


# --------------------------------------------------------------- features ----

def row_stats(sim, chunk):
    """Per-query top1, top2 and row mean of one model's similarities. These are
    the only things any gate is allowed to see: computed from the model's own
    scores over the real candidate pool, never from the gold."""
    n = sim.shape[0]
    top1 = np.empty(n, dtype=np.float32)
    top2 = np.empty(n, dtype=np.float32)
    mean = np.empty(n, dtype=np.float32)
    for s in range(0, n, chunk):
        block = sim[s:s + chunk]
        part = np.partition(block, -2, axis=1)
        top1[s:s + chunk] = part[:, -1]
        top2[s:s + chunk] = part[:, -2]
        mean[s:s + chunk] = block.mean(axis=1)
    return top1, top2, mean


def gate_features(split, chunk):
    """[n_queries, len(FEATURE_NAMES)]: the confidence signals of both models plus the degree of the query
    entity, the features of the learned gate (thesis 5.3.1)."""
    m1_top1, m1_top2, m1_mean = row_stats(split.sim1, chunk)
    m2_top1, m2_top2, m2_mean = row_stats(split.sim2, chunk)
    return np.stack([m1_top1, m1_top1 - m1_top2, m1_top1 - m1_mean,
                     m2_top1, m2_top1 - m2_top2, m2_top1 - m2_mean,
                     np.log1p(split.degrees_of_query)], axis=1).astype(np.float32)


def z_score(x):
    return (x - x.mean()) / max(float(x.std()), 1e-9)


# ------------------------------------------------- the four fusion methods ----
# Each returns a per-query alpha vector, or None for the rank-based method that
# does not express itself as an alpha at all.

def alpha_fixed(split, value):
    return np.full(split.n_queries, value, dtype=np.float32)


def alpha_conf_gate(split, tau, chunk):
    """Untrained per-query gate: whichever model is more confident RELATIVE to
    its own typical confidence on this split gets the larger weight."""
    m1_top1, m1_top2, _ = row_stats(split.sim1, chunk)
    m2_top1, m2_top2, _ = row_stats(split.sim2, chunk)
    delta = z_score(m1_top1 - m1_top2) - z_score(m2_top1 - m2_top2)
    return (1.0 / (1.0 + np.exp(-tau * delta))).astype(np.float32)


class Gate(nn.Module):
    """Predicts P(model1 ranks gold better than model2) for one query. That
    probability is used directly as the query's fusion weight."""

    def __init__(self, dim, hidden=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return torch.sigmoid(self.net(x)).squeeze(-1)


def gold_ranks(sim, n_matchable, chunk):
    """Rank of the gold target for every matchable query, against the matchable targets only (the columns
    0..n_matchable-1): the label of the learned gate compares these ranks of the two models. Ties are broken
    by lower target index."""
    ranks = np.empty(n_matchable, dtype=np.int64)
    for s in range(0, n_matchable, chunk):
        # Rows must stop at n_matchable: `sim` also has the dangling queries
        # below, and they have no gold column to index.
        e = min(s + chunk, n_matchable)
        block = sim[s:e, :n_matchable]
        idx = np.arange(s, e)
        gold = block[np.arange(e - s), idx][:, None]
        better = (block > gold).sum(axis=1)
        tie_before = ((block == gold) & (np.arange(n_matchable)[None, :] < idx[:, None])).sum(axis=1)
        ranks[s:e] = better + tie_before + 1
    return ranks


def train_gate(split, features, epochs, lr, chunk, log):
    """Fit the gate on this split's MATCHABLE queries (the only ones with a
    gold target, hence the only ones where "which model was better" is
    defined). Dangling queries still take part at inference: the gate reads only
    features they also have."""
    r_1 = gold_ranks(split.sim1, split.n_matchable, chunk)
    r_2 = gold_ranks(split.sim2, split.n_matchable, chunk)
    y = (r_1 < r_2).astype(np.float32)
    x = features[:split.n_matchable]

    # A single-class label set cannot teach a gate anything (it would fit a constant and reduce to fixed-alpha
    # while being reported as a separate mechanism), so stop.
    n_pos = int(y.sum())
    if n_pos < 10 or n_pos > len(y) - 10:
        raise SystemExit(
            f"learned-gate: degenerate labels, model1 ranks gold better on {n_pos}/{len(y)} "
            f"fitting queries. With one class this empty there is nothing to gate on; either the "
            f"two models are not complementary on this fold at all (a real finding, report it) or "
            f"the embeddings come from the wrong run.")

    # Standardise on this split's statistics and carry them to inference: raw features (cosines, log-degrees)
    # are on incomparable scales.
    mu, sigma = x.mean(axis=0), x.std(axis=0).clip(min=1e-9)
    xt = torch.from_numpy((x - mu) / sigma)
    yt = torch.from_numpy(y)

    torch.manual_seed(42)
    gate = Gate(x.shape[1])
    opt = torch.optim.Adam(gate.parameters(), lr=lr)
    # Class balance: ContrastEA wins most queries, so an unweighted loss would be minimised by "always
    # ContrastEA", a constant alpha = 1.
    pos_weight = float((1 - y).sum() / max(y.sum(), 1.0))
    loss_fn = nn.BCELoss(reduction="none")
    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        p = gate(xt)
        w = torch.where(yt > 0.5, torch.full_like(yt, pos_weight), torch.ones_like(yt))
        loss = (loss_fn(p.clamp(1e-7, 1 - 1e-7), yt) * w).mean()
        loss.backward()
        opt.step()
        if epoch == 1 or epoch % max(1, epochs // 4) == 0:
            with torch.no_grad():
                pred = (gate(xt) > 0.5).float()
                # balanced accuracy (mean of the per-class accuracies), since the loss is class-weighted
                tpr = (pred[yt > 0.5] > 0.5).float().mean().item() if (yt > 0.5).any() else float("nan")
                tnr = (pred[yt < 0.5] < 0.5).float().mean().item() if (yt < 0.5).any() else float("nan")
            log(f"    gate epoch {epoch:4d}: loss={loss.item():.4f}, "
                f"balanced acc={100 * (tpr + tnr) / 2:.2f}% (50% = no signal; "
                f"model1-better recall {100 * tpr:.1f}%, model2-better recall {100 * tnr:.1f}%)")

    log(f"    gate label balance: model1 better on {100 * y.mean():.1f}% of "
        f"{len(y)} matchable fitting queries (pos_weight={pos_weight:.2f})")
    return gate, mu, sigma


def alpha_learned_gate(split, features, gate, mu, sigma):
    with torch.no_grad():
        return gate(torch.from_numpy((features - mu) / sigma)).numpy().astype(np.float32)


# ------------------------------------------------------------- evaluation ----

def alpha_fuse_fn(alpha):
    """The per-query-weighted linear fusion, as a callable, so that `--save-queries` builds the shortlist with the
    same function the metrics were computed with."""
    return lambda m1, m2, s, e: alpha[s:e, None] * m1 + (1 - alpha[s:e, None]) * m2


def rrf_fuse_fn(k):
    """Reciprocal Rank Fusion, as a callable. Ranks are computed per row over
    the full candidate pool, independently for each model, so the two score
    scales never have to be reconciled."""
    def fuse(m1, m2, s, e):
        out = np.zeros_like(m1)
        for sim in (m1, m2):
            order = np.argsort(-sim, axis=1)
            rank = np.empty_like(order)
            np.put_along_axis(rank, order, np.arange(sim.shape[1])[None, :], axis=1)
            out += 1.0 / (k + rank + 1)
        return out
    return fuse


def evaluate_alpha(split, alpha, chunk, detector="fixed", override_mults=None):
    """Metrics for a per-query-weighted linear fusion."""
    return _evaluate(split, chunk, alpha_fuse_fn(alpha),
                     detector=detector, override_mults=override_mults)


def evaluate_rrf(split, k, chunk, detector="fixed", override_mults=None):
    """Metrics for Reciprocal Rank Fusion."""
    return _evaluate(split, chunk, rrf_fuse_fn(k), detector=detector,
                      override_mults=override_mults)


def save_queries(path, split, fuse, detector, override_mults,
                  queries, targets, topk, chunk, meta, alpha_vec=None):
    """Writes every query of the split with its outcome, its shortlist and the per-query signals the router is
    fitted on: the input of Stages 4 to 7, which never recompute the fused ranking.

    Every query, not only the wrongly rejected matchable ones: an LLM call can also fix an accepted matchable
    query with a wrong top-1, or reject an accepted dangling query (on that side "NONE" is the action).

    `gold_rank` is over the full candidate pool, the pool a shortlist is drawn from; it is -1 for dangling
    queries, which have no gold. The `p_*` / `margin` / `degree` / `alpha` columns are the router features
    (thesis 5.4.2)."""
    n_m, n_q = split.n_matchable, split.n_queries
    k = min(topk, split.sim1.shape[1])
    top1 = np.empty(n_q, dtype=np.int64)
    best_sim = np.empty(n_q, dtype=np.float32)
    second_sim = np.empty(n_q, dtype=np.float32)
    shortlist = np.empty((n_q, k), dtype=np.int64)
    shortlist_sim = np.empty((n_q, k), dtype=np.float32)
    gold_rank = np.full(n_q, -1, dtype=np.int64)

    for s in range(0, n_q, chunk):
        e = min(s + chunk, n_q)
        fused = fuse(split.sim1[s:e], split.sim2[s:e], s, e)
        rows = np.arange(e - s)
        part = np.argpartition(-fused, kth=k - 1, axis=1)[:, :k]
        order = np.argsort(-fused[rows[:, None], part], axis=1)
        idx = part[rows[:, None], order]
        shortlist[s:e] = idx
        shortlist_sim[s:e] = fused[rows[:, None], idx]
        top1[s:e] = idx[:, 0]
        best_sim[s:e] = shortlist_sim[s:e, 0]
        second_sim[s:e] = shortlist_sim[s:e, 1]
        if s < n_m:                       # only matchable queries have a gold
            m_end = min(e, n_m)
            block = fused[:m_end - s]
            gold = block[np.arange(m_end - s), np.arange(s, m_end)][:, None]
            gold_rank[s:m_end] = (block > gold).sum(axis=1) + 1

    p_fused = 1.0 - best_sim
    y_pred, _, _ = _reject_decision(split, p_fused, detector, override_mults)
    accepted = y_pred == 0
    is_dangling = split.labels.astype(bool)
    gold_idx = np.arange(n_q)
    correct = np.zeros(n_q, dtype=bool)
    correct[:n_m] = (top1[:n_m] == np.arange(n_m)) & accepted[:n_m]

    q, t = np.asarray(queries), np.asarray(targets)
    np.savez_compressed(
        path,
        query_uri=q,
        is_dangling=is_dangling,
        accepted=accepted,
        correct=correct,                          # analysis only, needs gold
        gold_uri=np.where(is_dangling, "", t[np.minimum(gold_idx, len(t) - 1)]),
        gold_rank=gold_rank,                      # -1 where no gold exists
        top1_uri=t[top1],                         # the answer of the fusion
        shortlist_uri=t[shortlist],               # [n_queries, k], best first
        shortlist_sim=shortlist_sim,
        # ---- router features (thesis 5.4.2) ----
        p_model1=split.p_dangling,                # 1 - best model1 similarity
        p_model2=split.p_dangling2,               # 1 - best model2 similarity
        p_fused=p_fused,                          # 1 - best fused similarity
        margin=best_sim - second_sim,             # how much top-1 stands out
        degree=split.degrees_of_query,
        alpha=(alpha_vec if alpha_vec is not None
               else np.full(n_q, np.nan, dtype=np.float32)),
        # ---- scalars to recompute Table-4 after the LLM answers ----
        n_matchable=n_m,
        n_accepted_total=int(accepted.sum()),
        n_correct=int(correct.sum()),
        **meta)
    return n_q, k, int((~accepted[:n_m]).sum())


DETECTORS = ("fixed", "fused", "override", "override-tuned")


def _reject_decision(split, p_fused, detector, override_mults=None):
    """Which queries to reject, and the score/threshold behind that call.

      fixed     model1 alone. The control: the same decisions whatever the ranking mechanism, so reject F1
                must be identical across mechanisms.
      fused     `1 - max_j sim_fused(i,j)`, the margin detector on the fused scores. Exposed to dilution:
                model2's nearest-neighbour distance can carry little dangling signal of its own.
      override  reject only when both model1's detector and the fused detector reject: it never changes a
                query model1 accepts, so it can only recover matchable queries wrongly rejected, paying in
                dangling queries that slip through. Both thresholds at their mean (multiplier 1.0).
      override-tuned  the same rule, each threshold `mean * mult`, the two multipliers grid-searched on valid
                half 1 per mechanism.

    Every threshold is the mean of the score it uses on the set being evaluated (times a multiplier for
    `override-tuned` only).
    """
    if detector == "fixed":
        score = split.p_dangling
    elif detector == "fused":
        score = p_fused
    elif detector in ("override", "override-tuned"):
        m_ce, m_fu = override_mults if override_mults is not None else (1.0, 1.0)
        thr_ce = float(split.p_dangling.mean()) * m_ce
        thr_fu = float(p_fused.mean()) * m_fu
        reject = (split.p_dangling >= thr_ce) & (p_fused >= thr_fu)
        return reject.astype(int), split.p_dangling, thr_ce
    else:
        raise ValueError(f"detector must be one of {DETECTORS}, got {detector!r}")

    threshold = float(score.mean())
    return (score >= threshold).astype(int), score, threshold


def _evaluate(split, chunk, fuse, detector="fixed", override_mults=None):
    """One chunked pass producing (a) each query's top-1 target over the full pool, for the alignment F1, (b) each
    matchable query's gold rank in the full pool, for the relaxed Hits@k, and (c) each query's best fused
    similarity, which the fused detectors score on."""
    n_m = split.n_matchable
    top1 = np.empty(split.n_queries, dtype=np.int64)
    best_sim = np.empty(split.n_queries, dtype=np.float32)
    ranks_full = np.empty(n_m, dtype=np.int64)

    for s in range(0, split.n_queries, chunk):
        e = min(s + chunk, split.n_queries)
        fused = fuse(split.sim1[s:e], split.sim2[s:e], s, e)
        top1[s:e] = fused.argmax(axis=1)
        best_sim[s:e] = fused.max(axis=1)

        if s < n_m:  # matchable rows in this chunk also need the relaxed rank
            m_end = min(e, n_m)
            idx = np.arange(s, m_end)
            # rank against every target column (the pool of this split: the split's targets, the dangling ones
            # and every other side-2 entity outside the seen links, the DBP2.0 relaxed protocol); ties broken
            # by lower target index
            full_block = fused[:m_end - s]
            full_gold = full_block[np.arange(full_block.shape[0]), idx][:, None]
            full_better = (full_block > full_gold).sum(axis=1)
            full_tie = ((full_block == full_gold)
                        & (np.arange(full_block.shape[1])[None, :] < idx[:, None])).sum(axis=1)
            ranks_full[s:m_end] = full_better + full_tie + 1

    # relaxed: matchable queries only, on the full pool of the split (thesis 6.3)
    hits = {k: round(100 * float((ranks_full <= k).mean()), 2) for k in TOP_K}
    relaxed = {"hits@k": hits, "mr": float(ranks_full.mean()), "mrr": float((1 / ranks_full).mean()),
               "pool_size": int(split.sim1.shape[1])}

    # The fused analogue of the margin detector's score. Under rrf the fused score is a sum of reciprocal ranks,
    # not a similarity, so `1 - max` is not a distance; it is still monotone in "how good is the best
    # candidate", which is all a self-calibrated threshold needs.
    p_fused = 1.0 - best_sim
    y_pred, score, threshold = _reject_decision(split, p_fused, detector, override_mults)
    detection = {**precision_recall_f1(split.labels, y_pred), "decision_threshold": threshold}

    accepted = y_pred == 0
    n_accepted_total = int(accepted.sum())
    matchable_accepted = accepted[:n_m]
    n_accepted_matchable = int(matchable_accepted.sum())
    n_correct = int(((top1[:n_m] == np.arange(n_m)) & matchable_accepted).sum())
    table4 = alignment_precision_recall_f1(n_correct, n_accepted_total, n_m)

    # the residual: matchable queries the detector still rejects (logged only)
    still_rejected_matchable = int((~matchable_accepted).sum())

    return {**detection, "relaxed": relaxed, "table4": table4,
            "n_accepted_matchable": n_accepted_matchable,
            "still_rejected_matchable": still_rejected_matchable,
            "accepted_top1_acc": (100 * n_correct / n_accepted_matchable
                                  if n_accepted_matchable else float("nan"))}


# ------------------------------------------------------------------- main ----

def pick_smallest_on_tie(scored):
    """`scored` is [(f1, param)]; returns the param with the best F1, breaking
    exact ties toward the smallest parameter value (the tie rule of thesis 5.3.3). The multiplier grids and the
    joint selection use `max(..., key=...)` instead, which returns the first maximal element in grid order.
    """
    best_f1 = max(f1 for f1, _ in scored)
    return min(param for f1, param in scored if f1 == best_f1)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags_kv = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)

    missing = [f for f in ("dataset", "model1", "model2") if f not in flags_kv]
    if missing or args:
        raise SystemExit(__doc__)
    dataset_name = flags_kv["dataset"]
    fold_num = int(flags_kv.get("fold", 1))
    base_dir = Path(__file__).resolve().parent.parent
    m1_path, m2_path = flags_kv["model1"], flags_kv["model2"]
    model1_name = flags_kv.get("model1-name", "model1")
    model2_name = flags_kv.get("model2-name", "model2")
    alphas = (tuple(float(x) for x in flags_kv["alphas"].split(",")) if "alphas" in flags_kv
              else DEFAULT_ALPHAS)
    rrf_ks = (tuple(int(x) for x in flags_kv["rrf-ks"].split(",")) if "rrf-ks" in flags_kv
              else DEFAULT_RRF_KS)
    taus = (tuple(float(x) for x in flags_kv["taus"].split(",")) if "taus" in flags_kv
            else DEFAULT_TAUS)
    gate_epochs = int(flags_kv.get("gate-epochs", 300))
    gate_lr = float(flags_kv.get("gate-lr", 0.01))
    chunk = int(flags_kv.get("chunk", 512))
    log = print
    # wall time of every phase, printed as "[time] <phase>: <s>s" (the costs of thesis 7.6); no result depends
    # on it
    _clock = [time.perf_counter()]
    _t0 = _clock[0]

    def phase(name):
        now = time.perf_counter()
        print(f"[time] {name}: {now - _clock[0]:.1f}s", flush=True)
        _clock[0] = now

    dataset_dir = base_dir / "data" / "datasets" / dataset_name

    m1_lookup, m1_dim = load_embeds(m1_path, model1_name)
    m2_lookup, m2_dim = load_embeds(m2_path, model2_name)
    degrees = entity_degrees(dataset_dir)
    phase("load embeddings and degrees")

    print(f"Dataset: {dataset_dir}, fold={fold_num}")
    print(f"{model1_name}: {len(m1_lookup)} URIs, dim {m1_dim} | "
          f"{model2_name}: {len(m2_lookup)} URIs, dim {m2_dim}")

    valid = build_split(dataset_dir, fold_num, "valid", m1_lookup, m2_lookup, degrees)
    test = build_split(dataset_dir, fold_num, "test", m1_lookup, m2_lookup, degrees)
    fit, sel = halve(valid, 0), halve(valid, 1)
    phase("build splits (similarity matrices)")
    print(f"valid: {valid.n_matchable} matchable + {valid.n_dangling} dangling "
          f"-> fit half {fit.n_matchable}+{fit.n_dangling}, select half {sel.n_matchable}+{sel.n_dangling}")
    print(f"test:  {test.n_matchable} matchable + {test.n_dangling} dangling "
          f"(trivial reject baseline {test.trivial_baseline():.4f})\n")

    fit_feats = gate_features(fit, chunk)
    sel_feats = gate_features(sel, chunk)
    test_feats = gate_features(test, chunk)
    phase("gate features")

    # ---- fit each method's parameters on valid half 1 ----
    print("=== Fitting parameters on valid half 1 (by Table-4 F1) ===")
    best = {}

    print("  [1] fixed-alpha")
    scored = [(evaluate_alpha(fit, alpha_fixed(fit, a), chunk)["table4"]["f1"], a) for a in alphas]
    for f1, a in scored:
        print(f"    alpha={a:<5} table4 F1={f1:.4f}")
    best["fixed-alpha"] = pick_smallest_on_tie(scored)
    phase("fit fixed-alpha")

    print("  [2] rrf")
    scored = [(evaluate_rrf(fit, k, chunk)["table4"]["f1"], k) for k in rrf_ks]
    for f1, k in scored:
        print(f"    k={k:<5} table4 F1={f1:.4f}")
    best["rrf"] = pick_smallest_on_tie(scored)
    phase("fit rrf")

    print("  [3] conf-gate")
    scored = [(evaluate_alpha(fit, alpha_conf_gate(fit, t, chunk), chunk)["table4"]["f1"], t) for t in taus]
    for f1, t in scored:
        print(f"    tau={t:<5} table4 F1={f1:.4f}")
    best["conf-gate"] = pick_smallest_on_tie(scored)
    phase("fit conf-gate")

    print("  [4] learned-gate")
    gate, gate_mu, gate_sigma = train_gate(fit, fit_feats, gate_epochs, gate_lr, chunk, log)
    phase("fit learned-gate (training)")

    print(f"\nFitted: fixed-alpha a={best['fixed-alpha']}, rrf k={best['rrf']}, "
          f"conf-gate tau={best['conf-gate']}, learned-gate (FFN on {len(FEATURE_NAMES)} features)\n")

    # ---- per-mechanism weights / evaluation, shared by the diagnostic table
    # below and by joint selection ----
    MECHANISMS = ("fixed-alpha", "rrf", "conf-gate", "learned-gate")

    def mechanism_weights(mech, split, feats):
        if mech == "fixed-alpha":
            return alpha_fixed(split, best["fixed-alpha"])
        if mech == "conf-gate":
            return alpha_conf_gate(split, best["conf-gate"], chunk)
        if mech == "learned-gate":
            return alpha_learned_gate(split, feats, gate, gate_mu, gate_sigma)
        raise ValueError(mech)  # rrf has no alpha, handled separately below

    def evaluate_mechanism(split, feats, mech, det, override_mults=None):
        if mech == "rrf":
            return evaluate_rrf(split, best["rrf"], chunk, detector=det, override_mults=override_mults)
        weights = mechanism_weights(mech, split, feats)
        return evaluate_alpha(split, weights, chunk, detector=det, override_mults=override_mults)

    # ---- the single model the verdict compares against (model1 alone, its own detector) ----
    test_trivial = test.trivial_baseline()
    m1_alone = evaluate_alpha(test, alpha_fixed(test, 1.0), chunk)
    phase("single model (test)")

    def pick_best(scored):
        """`scored` is [(metrics, params)]; returns the pair with the best alignment F1 (the first one in grid
        order on an exact tie). Used for the multiplier grids and for the joint selection."""
        return max(scored, key=lambda x: x[0]["table4"]["f1"])

    # ---- threshold multipliers of override-tuned, fitted per mechanism on valid half 1 (the fused score's
    # distribution depends on the mechanism) ----
    override_mults_grid = (tuple(float(x) for x in flags_kv["override-mults"].split(","))
                            if "override-mults" in flags_kv else DEFAULT_OVERRIDE_MULTS)
    override_mults_by_mech = {}
    phase("selection helpers")
    print(f"\n=== threshold multipliers grid-searched on FIT, per mechanism ===")
    for mech in MECHANISMS:
        scored = [(evaluate_mechanism(fit, fit_feats, mech, "override-tuned",
                                       override_mults=(m_ce, m_fu)), (m_ce, m_fu))
                  for m_ce in override_mults_grid for m_fu in override_mults_grid]
        m_fit, mults_m = pick_best(scored)
        phase(f"grid override-tuned, {len(scored)} points [{mech}]")
        override_mults_by_mech[mech] = mults_m
        print(f"  [{mech}] override-tuned:  thr_ce={mults_m[0]}, thr_fu={mults_m[1]} "
              f"(fit F1={m_fit['table4']['f1']:.4f}, residual={m_fit['still_rejected_matchable']})")

    def mults_for(mech, det):
        return override_mults_by_mech[mech] if det == "override-tuned" else None

    det_header = (f"  {'detector':<26} {'rejP':>6} {'rejR':>6} {'rejF1':>7} {'delta':>7} | "
                  f"{'T4-P':>6} {'T4-R':>6} {'T4-F1':>7} | {'matchable still rejected':>25}")

    # ---- joint selection (thesis 5.3.3): the 4 mechanisms x 4 detectors, picked together on valid half 2 ----
    sel_trivial = sel.trivial_baseline()
    print(f"\n=== Joint selection: {len(MECHANISMS)}x{len(DETECTORS)} matrix on valid half 2 ===")
    sel_matrix = {}
    for mech in MECHANISMS:
        print(f"\n  [{mech}]")
        print(det_header)
        for det in DETECTORS:
            m = evaluate_mechanism(sel, sel_feats, mech, det, override_mults=mults_for(mech, det))
            sel_matrix[(mech, det)] = m
            t4 = m["table4"]
            print(f"  {det:<26} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>7.3f} "
                  f"{m['f1'] - sel_trivial:>+7.3f} | {t4['precision']:>6.3f} {t4['recall']:>6.3f} "
                  f"{t4['f1']:>7.4f} | {m['still_rejected_matchable']:>25}")

    w, (winner_mech, winner_det) = pick_best([(v, k) for k, v in sel_matrix.items()])
    print(f"\n  -> selected on validation: "
          f"mechanism={winner_mech}, detector={winner_det} "
          f"(table4 F1={w['table4']['f1']:.4f}, residual={w['still_rejected_matchable']})")

    phase("joint selection matrix (valid half 2)")
    # ---- on TEST only the selected pair, and its mechanism with the `fixed` detector for the ----
    # residual below; selection above never read this.
    print(f"\n=== Selected pair on TEST, fold {fold_num} (selection above never read this) ===")
    print(det_header)
    test_cells = {}
    for det in dict.fromkeys((winner_det, "fixed")):
        m = evaluate_mechanism(test, test_feats, winner_mech, det,
                               override_mults=mults_for(winner_mech, det))
        test_cells[det] = m
        t4 = m["table4"]
        marker = "  <- selected on validation" if det == winner_det else ""
        print(f"  {det:<26} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>7.3f} "
              f"{m['f1'] - test_trivial:>+7.3f} | {t4['precision']:>6.3f} {t4['recall']:>6.3f} "
              f"{t4['f1']:>7.4f} | {m['still_rejected_matchable']:>25}{marker}")

    best_full = test_cells[winner_det]
    fixed_residual = test_cells["fixed"]["still_rejected_matchable"]
    best_residual = best_full["still_rejected_matchable"]
    m1_t4 = m1_alone["table4"]["f1"]
    m1_h1 = m1_alone["relaxed"]["hits@k"][1]

    phase("selected pair (test)")
    print(f"\n=== Verdict, fold {fold_num} ===")
    print(f"  best single model ({model1_name}):     table4 F1={m1_t4:.4f}, Hits@1={m1_h1:.2f}%")
    print(f"  jointly selected: mechanism={winner_mech}, detector={winner_det}")
    print(f"    table4 F1={best_full['table4']['f1']:.4f} "
          f"({best_full['table4']['f1'] - m1_t4:+.4f} vs single model)")

    # ---- what is left for an LLM ----
    print(f"\n=== Residual for the LLM fallback ===")
    print(f"  matchable queries still wrongly rejected, detector 'fixed' ({model1_name} alone): "
          f"{fixed_residual}")
    print(f"  ... with the jointly selected combo:                                              "
          f"{best_residual}")
    if fixed_residual:
        print(f"  reduction: {fixed_residual - best_residual:+d} queries "
              f"({100 * (fixed_residual - best_residual) / fixed_residual:+.1f}%)")
    print("  These queries are what the router and the LLM stage can still recover (Stages 4 and 5).")

    phase("verdict and residual")

    # ---- hand every query over to the LLM stage, if asked ----
    def dump(flag, which_split, feats, uris, label):
        a_vec = None if winner_mech == "rrf" else mechanism_weights(winner_mech, which_split, feats)
        fuse = rrf_fuse_fn(best["rrf"]) if winner_mech == "rrf" else alpha_fuse_fn(a_vec)
        n_q, k_used, n_res = save_queries(
            flags_kv[flag], which_split, fuse, winner_det,
            mults_for(winner_mech, winner_det), uris[0], uris[1],
            int(flags_kv.get("topk", 10)), chunk,
            meta=dict(fold=fold_num, mechanism=winner_mech, detector=winner_det,
                      model1=model1_name, model2=model2_name, split=label),
            alpha_vec=a_vec)
        print(f"  {flags_kv[flag]}: {n_q} queries ({label}), top-{k_used} shortlist, "
              f"residual {n_res}")

    if "save-queries" in flags_kv or "save-queries-valid" in flags_kv:
        print(f"\n=== Queries written for the LLM stage "
              f"({winner_mech} + {winner_det}, the configuration selected above) ===")
    if "save-queries" in flags_kv:
        dump("save-queries", test, test_feats,
             query_set(dataset_dir, fold_num, "test")[:2], "test")
    if "save-queries-valid" in flags_kv:
        # valid half 2, the half the pair was selected on (thesis 5.4.3): half 1 trained the learned gate, so its
        # fused scores are optimistic there, while half 2 only informed one choice among 16 cells
        vq, vt, _, _ = query_set(dataset_dir, fold_num, "valid")
        q_keep, t_keep, _, _ = halve_indices(valid.n_matchable, valid.n_queries,
                                             valid.sim1.shape[1], 1)
        dump("save-queries-valid", sel, sel_feats,
             ([vq[i] for i in q_keep], [vt[i] for i in t_keep]), "valid-h2")
    phase("save queries (top-k shortlists)")
    print(f"[time] stage3_fusion.py total: {time.perf_counter() - _t0:.1f}s", flush=True)
