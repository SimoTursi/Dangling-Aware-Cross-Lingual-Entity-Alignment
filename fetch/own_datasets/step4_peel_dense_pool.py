"""
Own datasets, step 4: peel to a dense pool (thesis, Appendix A, step 4).

DBP2.0 (Sun et al., ACL 2021, S2.2) removes random entities from two subgraphs whose entities all have a
counterpart, taken to be dense. Random removal on the sparse pool of step 3 collapses: a triple survives only if
both its ends are kept (the p^2 effect), so a small random sample loses most of its edges. This step first
shrinks the pool to a dense one of exactly S pairs, S = N * (1 + r_EN + r_XX) with r = share / (1 - share), so
that the random deletion of step 5 starts from the density the paper assumes.

Peeling: one pair at a time, the pair with the lowest average degree (mean of its EN and its other-side degree)
is removed and the degrees of its neighbours are updated (lazy-deletion min-heap). To reach S exactly with no
isolated pair: peel to S * (1 + overshoot), drop isolated pairs until stable, then refine to S in small steps,
dropping isolated pairs after each (peel_clean_to_exact).

Input : data/raw/general_ids_<lang>/prefiltered_alignment.tsv, prefiltered_rel_triples_{en,<lang>}.tsv (step 3)
Output: data/raw/general_ids_<lang>/dbp2_dense_pool_<tag>.tsv (tag = --tag, default the target), read by step 5
        with the same tag and ratios

Usage:
    python3 step4_peel_dense_pool.py --lang=it|fr|ja --target-matchable=15000 \\
        --en-unaligned-ratio=0.30 --it-unaligned-ratio=0.30 --tag=15000_sym30
(--it-unaligned-ratio is the share of the non-English side, whatever --lang is.)
"""

import csv
import heapq
import sys
from collections import defaultdict
from pathlib import Path

# defaults: about the dangling shares of DBP2.0's FR-EN (Table 1); every dataset of the thesis passes its own
EN_UNALIGNED_RATIO_DEFAULT = 0.555
IT_UNALIGNED_RATIO_DEFAULT = 0.440


def load_tsv(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return [tuple(row) for row in csv.reader(f, delimiter="\t")]


def save_tsv(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerows(rows)


def load_adjacency(triples, candidates):
    """Undirected adjacency, restricted to entities in `candidates` on
    BOTH ends (closed filter, this project's standing convention) and
    with self-loops dropped."""
    adj = defaultdict(list)
    for s, p, o in triples:
        if s in candidates and o in candidates and s != o:
            adj[s].append(o)
            adj[o].append(s)
    return adj


def degree_of(adj_en, adj_it, en_set, it_set):
    deg_en = {e: sum(1 for n in adj_en.get(e, []) if n in en_set) for e in en_set}
    deg_it = {i: sum(1 for n in adj_it.get(i, []) if n in it_set) for i in it_set}
    return deg_en, deg_it


def peel_by_count(pool_pairs, en_set, it_set, n_remove, adj_en, adj_it, it_of_en, en_of_it):
    """Remove n_remove pairs one at a time, always the pair with the
    lowest (deg_en + deg_it)/2, updating affected neighbours' degree
    incrementally via a lazy-deletion heap (see the module docstring)."""
    deg_en, deg_it = degree_of(adj_en, adj_it, en_set, it_set)
    alive_en, alive_it = set(en_set), set(it_set)

    def score(e, i):
        return (deg_en[e] + deg_it[i]) / 2.0

    heap = [(score(e, i), e, i) for e, i in pool_pairs]
    heapq.heapify(heap)
    n_alive = len(pool_pairs)
    target = n_alive - n_remove

    while n_alive > target:
        s, e, i = heapq.heappop(heap)
        if e not in alive_en or i not in alive_it:
            continue  # stale entry, already removed
        cur = score(e, i)
        if abs(cur - s) > 1e-9:
            heapq.heappush(heap, (cur, e, i))  # stale score, re-push updated
            continue
        alive_en.discard(e)
        alive_it.discard(i)
        n_alive -= 1
        for n in adj_en.get(e, []):
            if n in alive_en:
                deg_en[n] -= 1
                i_n = it_of_en[n]
                if i_n in alive_it:
                    heapq.heappush(heap, (score(n, i_n), n, i_n))
        for m in adj_it.get(i, []):
            if m in alive_it:
                deg_it[m] -= 1
                e_m = en_of_it[m]
                if e_m in alive_en:
                    heapq.heappush(heap, (score(e_m, m), e_m, m))

    new_pairs = [(e, i) for e, i in pool_pairs if e in alive_en and i in alive_it]
    return new_pairs, alive_en, alive_it


def drop_isolated_to_fixed_point(pool_pairs, en_set, it_set, adj_en, adj_it):
    """Isolated-pair pruning: removing a
    pair can drop a neighbour to degree 0, so repeat until stable."""
    while True:
        deg_en, deg_it = degree_of(adj_en, adj_it, en_set, it_set)
        new_pairs = [(e, i) for e, i in pool_pairs if deg_en.get(e, 0) > 0 and deg_it.get(i, 0) > 0]
        if len(new_pairs) == len(pool_pairs):
            return pool_pairs, en_set, it_set
        pool_pairs = new_pairs
        en_set = {p[0] for p in pool_pairs}
        it_set = {p[1] for p in pool_pairs}


def peel_clean_to_exact(pairs, adj_en, adj_it, it_of_en, en_of_it, S_target, overshoot_frac=0.05):
    """Overshoot and isolated-pair cleanup, then refinement to the exact target in SMALL steps.

    A single jump from the overshoot buffer to the target, followed by one cleanup, can cascade below the
    target, and peeling cannot add pairs back. So the refinement removes 20% of the remaining margin at a
    time (never more than needed) and cleans isolated pairs after every step."""
    en_all = set(it_of_en.keys())
    it_all = set(en_of_it.keys())
    S_over = int(S_target * (1 + overshoot_frac))

    cur, en_s, it_s = peel_by_count(pairs, en_all, it_all, len(pairs) - S_over, adj_en, adj_it, it_of_en, en_of_it)
    cur, en_s, it_s = drop_isolated_to_fixed_point(cur, en_s, it_s, adj_en, adj_it)
    print(f"  overshoot to {S_over}, after the cleanup: {len(cur)} pairs")

    while len(cur) > S_target:
        gap = len(cur) - S_target
        step = max(1, min(gap, int(0.2 * gap) or 1))
        cur, en_s, it_s = peel_by_count(cur, en_s, it_s, step, adj_en, adj_it, it_of_en, en_of_it)
        cur, en_s, it_s = drop_isolated_to_fixed_point(cur, en_s, it_s, adj_en, adj_it)
    print(f"  refined to {len(cur)} pairs (target {S_target})")

    if len(cur) < S_target:
        print(f"  NOTE: landed {S_target - len(cur)} pairs below the exact target (the last isolated-pair "
              f"cleanup removed a few more than expected); step 5 tolerates a slightly smaller pool.")

    deg_en, deg_it = degree_of(adj_en, adj_it, en_s, it_s)
    n_iso = sum(1 for e, i in cur if deg_en.get(e, 0) == 0 or deg_it.get(i, 0) == 0)
    print(f"  FINAL: {len(cur)} pairs, isolated left: {n_iso}, "
          f"mean degree EN/other = {sum(deg_en.values())/len(en_s):.2f} / {sum(deg_it.values())/len(it_s):.2f}")
    return cur


if __name__ == "__main__":
    flags_kv = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    KNOWN_FLAGS = {"target-matchable", "en-unaligned-ratio", "it-unaligned-ratio", "overshoot", "tag", "lang"}
    unknown = sorted(set(flags_kv) - KNOWN_FLAGS)
    if unknown:
        sys.exit(f"Unknown flag(s): {', '.join('--' + f for f in unknown)}\n"
                 f"Known: {', '.join('--' + f for f in sorted(KNOWN_FLAGS))}")

    target_matchable = int(flags_kv.get("target-matchable", 15000))
    en_ratio = float(flags_kv.get("en-unaligned-ratio", EN_UNALIGNED_RATIO_DEFAULT))
    it_ratio = float(flags_kv.get("it-unaligned-ratio", IT_UNALIGNED_RATIO_DEFAULT))
    overshoot = float(flags_kv.get("overshoot", 0.05))
    suffix = f"_{flags_kv['tag']}" if "tag" in flags_kv else f"_{target_matchable}"

    r_en = en_ratio / (1 - en_ratio)
    r_it = it_ratio / (1 - it_ratio)
    S_target = round(target_matchable * (1 + r_en + r_it))
    print(f"target_matchable={target_matchable}  en_ratio={en_ratio}  it_ratio={it_ratio}")
    print(f"S needed (dense pool before the deletion) = {S_target}\n")

    # --lang (it default, fr, ja) picks the non-EN side; every
    # "it" name in this file then means "the non-EN side". The data must
    # come from steps 1 to 3 run with the same --lang.
    lang = flags_kv.get("lang", "it")
    if lang not in ("it", "fr", "ja"):
        sys.exit(f"--lang must be it, fr or ja, got {lang!r}")
    base_dir = Path(__file__).resolve().parent.parent.parent
    data_dir = base_dir / "data" / "raw" / f"general_ids_{lang}"

    pairs = load_tsv(data_dir / "prefiltered_alignment.tsv")
    if S_target > len(pairs):
        sys.exit(f"S needed ({S_target}) exceeds the whole prefiltered pool ({len(pairs)} pairs): "
                  f"lower --target-matchable or the dangling shares.")
    print(f"Starting pool: {len(pairs)} pairs (prefiltered_alignment.tsv)\n")

    it_of_en = {e: i for e, i in pairs}
    en_of_it = {i: e for e, i in pairs}

    rel_en = load_tsv(data_dir / "prefiltered_rel_triples_en.tsv")
    rel_it = load_tsv(data_dir / f"prefiltered_rel_triples_{lang}.tsv")
    adj_en = load_adjacency(rel_en, set(it_of_en.keys()))
    adj_it = load_adjacency(rel_it, set(en_of_it.keys()))

    print("Peeling by lowest average degree, with overshoot and isolated-pair cleanup...")
    dense_pool = peel_clean_to_exact(pairs, adj_en, adj_it, it_of_en, en_of_it, S_target, overshoot)

    out_path = data_dir / f"dbp2_dense_pool{suffix}.tsv"
    save_tsv(dense_pool, out_path)
    print(f"\nWritten {out_path} ({len(dense_pool)} pairs).")
