"""ZH-EN twin, step 4: the matchable pairs (thesis, Appendix A, twin step 4).

The paper's step (2) removes entities at random; on the graph of step 3 that leaves far fewer triples and a far
lower neighbour overlap than the official dataset (thesis, Appendix A.2, twin step 4). So the matchable pairs are
chosen by connectivity: each pair of step 3 is a node, a link between two pairs weighs 1 per side on which it
exists plus beta when it exists on both, and the least connected pairs are peeled in waves of 10% until the
official matchable count (33,183, Table 1) is left.

Knobs (defaults = the twin of the thesis, chosen by the sweep of thesis Section 4.4):
  --beta=B   extra weight for a link present on both sides (default 1.5)
  --sigma=S  noise on the peeling criterion, degree * exp(S * N(0,1)); 0 = pure degree (default 0)

Input : data/raw/zh_en_twin/prefiltered_*.tsv (step 3)
Output: data/raw/zh_en_twin/selection_links.tsv (zh_uri <TAB> en_uri, in selection order: the order of the links
        feeds the fold split), selection_rng_state_after_step4.json (the random generator, seed 1, continued by step 5)

Usage (CPU node, a few minutes, 16 GB):
    python3 fetch/zh_en_twin/step4_select_matchable.py
"""
import json
import math
import random
import sys
from collections import defaultdict

from twin_common import OFF, RNG_STATE_FILE, SEL_FILES, load_graph, save_tsv

WAVE = 0.10     # fraction of the pairs alive removed per wave (step 4 only; step 5 picks one pair at a time)
SEED = 1


def side_adjacency(core, triples, side):
    pos = {pair[side]: i for i, pair in enumerate(core)}
    adj = defaultdict(set)
    for s, _, o in triples:
        i, j = pos[s], pos[o]
        if i != j:
            adj[i].add(j)
            adj[j].add(i)
    return adj


def select_matchable(n_pairs, zadj, eadj, target, rng, sigma=0.0, beta=0.0, verbose=True):
    weight = defaultdict(lambda: defaultdict(int))
    for adj in (zadj, eadj):
        for i, nb in adj.items():
            for j in nb:
                weight[i][j] += 1
    if beta:   # bonus for links present on BOTH sides: they are what the neighbor overlap counts
        for i, nb in zadj.items():
            for j in nb & eadj.get(i, set()):
                weight[i][j] += beta
    deg = {i: sum(weight[i].values()) for i in range(n_pairs)}
    alive = set(range(n_pairs))
    while len(alive) > target:
        k = min(max(1, int(len(alive) * WAVE)), len(alive) - target)
        noise = {i: math.exp(sigma * rng.gauss(0, 1)) if sigma else 1.0 for i in alive}
        victims = sorted(alive, key=lambda i: (deg[i] * noise[i], rng.random()))[:k]
        for v in victims:
            alive.discard(v)
        for v in victims:
            for j, w in weight[v].items():
                if j in alive:
                    deg[j] -= w
        if verbose:
            print(f"  peel: {len(alive)} pairs left", flush=True)
    return sorted(alive)


def save_rng_state(rng):
    version, internal, gauss_next = rng.getstate()
    RNG_STATE_FILE.write_text(json.dumps({"version": version, "internal": list(internal), "gauss_next": gauss_next}))


def load_rng_state():
    s = json.loads(RNG_STATE_FILE.read_text())
    rng = random.Random()
    rng.setstate((s["version"], tuple(s["internal"]), s["gauss_next"]))
    return rng


def main():
    flags = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    sigma = float(flags.get("sigma", 0))
    beta = float(flags.get("beta", 1.5))
    core, tz, te = load_graph()
    zadj = side_adjacency(core, tz, 0)
    eadj = side_adjacency(core, te, 1)
    rng = random.Random(SEED)
    match = select_matchable(len(core), zadj, eadj, OFF["aligned"], rng, sigma, beta)
    save_tsv([core[i] for i in match], SEL_FILES["match"])
    save_rng_state(rng)
    print(f"{len(match)} matchable pairs (sigma={sigma}, beta={beta}) saved to {SEL_FILES['match']}")


if __name__ == "__main__":
    sys.exit(main())
