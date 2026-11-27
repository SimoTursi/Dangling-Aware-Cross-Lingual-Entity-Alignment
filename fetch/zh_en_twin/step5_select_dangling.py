"""ZH-EN twin, step 5: the dangling entities (thesis, Appendix A, twin step 5).

The pairs that are not matchable are split into ZH-dangling (the EN side is removed) and EN-dangling (the ZH side
is removed), with the official counts of Table 1. Each group is grown one pair at a time around what is kept,
first ZH on the Chinese graph, then EN on the English graph among the pairs left: a pair is drawn with
probability proportional to (links to what is kept)^alpha, and the counts of its neighbours are updated before
the next pick. The pairs no group takes are dropped.

The draw is a wheel: one random number, and the pair whose slice it falls in, slices of size links^alpha laid in
the order of the pair indexes (fixed by prefiltered_links.tsv), with the neighbour lists built from the triples in
file order. No choice depends on the order in which Python visits a set, so every run draws the same pairs. Pairs
with no link to what is kept are drawn (uniformly, same wheel) only when no linked pair is left.

Knob (default = the twin of the thesis, chosen by the sweep of thesis Section 4.4):
  --alpha=A  exponent of the draw; "inf" = always the most linked, lowest index on ties (default 1)

Input : data/raw/zh_en_twin/prefiltered_*.tsv (step 3), selection_links.tsv and
        selection_rng_state_after_step4.json (step 4: the generator continues where step 4 left it)
Output: data/raw/zh_en_twin/selection_dangling_zh.tsv, selection_dangling_en.tsv (one URI per line, in selection
        order); prints the statistics of the selection next to the official ones

Usage (CPU node, a few minutes, 16 GB):
    python3 fetch/zh_en_twin/step5_select_dangling.py
"""
import heapq
import random
import sys

from step4_select_matchable import load_rng_state, select_matchable, side_adjacency
from twin_common import OFF, RAW, SEL_FILES, evaluate, load_graph, load_matchable, save_tsv


class Wheel:
    """Slices of non-negative size over the pair indexes 0..n-1, in index order (a Fenwick tree, so that changing
    a slice and drawing cost O(log n)); draw(u) returns the index whose slice holds u, u in [0, total)."""

    def __init__(self, n):
        self.n = n
        self.tree = [0.0] * (n + 1)
        self.w = [0.0] * n
        self.top = 1 << n.bit_length()

    def set(self, i, value):
        d = value - self.w[i]
        if d == 0:
            return
        self.w[i] = value
        i += 1
        while i <= self.n:
            self.tree[i] += d
            i += i & -i

    def total(self):
        s, i = 0.0, self.n
        while i > 0:
            s += self.tree[i]
            i -= i & -i
        return s

    def draw(self, u):
        pos, step = 0, self.top
        while step:
            nxt = pos + step
            if nxt <= self.n and self.tree[nxt] <= u:
                pos = nxt
                u -= self.tree[nxt]
            step >>= 1
        return min(pos, self.n - 1)


def grow(adj, kept, pool, quota, n_pairs, rng, alpha=None, verbose=True):
    """Add `quota` pairs from `pool`, one at a time, each drawn with probability proportional to
    (links to the kept part)^alpha; alpha None = always the most linked (lowest index on ties)."""
    pool = set(pool)
    score = [0] * n_pairs
    for i in sorted(kept):
        for j in sorted(adj.get(i, ())):
            if j in pool:
                score[j] += 1
    linked = Wheel(n_pairs)    # slices links^alpha, linked candidates only
    unlinked = Wheel(n_pairs)  # slice 1 for every candidate, used when nothing linked is left
    weight = (lambda s: float(s)) if alpha is None else (lambda s: float(s) ** alpha)
    for j in sorted(pool):
        unlinked.set(j, 1.0)
        if score[j] > 0:
            linked.set(j, weight(score[j]))
    heap = [(-score[j], j) for j in sorted(pool) if score[j] > 0] if alpha is None else []
    heapq.heapify(heap)
    chosen = []
    step = max(1, quota // 10)
    while len(chosen) < quota and pool:
        tot = linked.total()
        if tot > 1e-9:
            if alpha is None:   # the most linked, lowest index on ties (lazy heap: stale entries are skipped)
                while heap and (heap[0][1] not in pool or -heap[0][0] != score[heap[0][1]]):
                    heapq.heappop(heap)
                c = heapq.heappop(heap)[1]
            else:
                c = linked.draw(rng.random() * tot)
                if c not in pool or score[c] == 0:   # float guard: the same draw by a scan in index order
                    u, acc, c = rng.random() * tot, 0.0, None
                    for j in sorted(pool):
                        acc += linked.w[j]
                        if linked.w[j] > 0 and acc > u:
                            c = j
                            break
        else:
            c = unlinked.draw(rng.random() * unlinked.total())
        chosen.append(c)
        pool.discard(c)
        linked.set(c, 0.0)
        unlinked.set(c, 0.0)
        for j in sorted(adj.get(c, ())):
            if j in pool:
                score[j] += 1
                linked.set(j, weight(score[j]))
                if alpha is None:
                    heapq.heappush(heap, (-score[j], j))
        if verbose and len(chosen) % step == 0:
            print(f"  grow: {len(chosen)} of {quota}", flush=True)
    return chosen


def select_dangling(n_pairs, zadj, eadj, match, rng, alpha, verbose=True):
    n_zd = OFF["zh_entities"] - OFF["aligned"]
    n_ed = OFF["en_entities"] - OFF["aligned"]
    rest = set(range(n_pairs)) - set(match)
    zdang = grow(zadj, match, rest, n_zd, n_pairs, rng, alpha, verbose)
    edang = grow(eadj, match, rest - set(zdang), n_ed, n_pairs, rng, alpha, verbose)
    return zdang, edang


def select(core, zadj, eadj, sigma, alpha, seed, beta=0.0, verbose=True):
    """Steps 4 and 5 in one call, with one generator."""
    rng = random.Random(seed)
    match = select_matchable(len(core), zadj, eadj, OFF["aligned"], rng, sigma, beta, verbose)
    zdang, edang = select_dangling(len(core), zadj, eadj, match, rng, alpha, verbose)
    return match, zdang, edang


def main():
    flags = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    alpha = None if flags.get("alpha", "1") == "inf" else float(flags.get("alpha", "1"))
    core, tz, te = load_graph()
    zadj = side_adjacency(core, tz, 0)
    eadj = side_adjacency(core, te, 1)
    match = load_matchable(core)
    rng = load_rng_state()
    zdang, edang = select_dangling(len(core), zadj, eadj, match, rng, alpha)
    evaluate(core, tz, te, match, zdang, edang, f"alpha={alpha}")
    save_tsv([(core[i][0],) for i in zdang], SEL_FILES["zdang"])
    save_tsv([(core[i][1],) for i in edang], SEL_FILES["edang"])
    print(f"dangling selection saved to {RAW}")


if __name__ == "__main__":
    sys.exit(main())
