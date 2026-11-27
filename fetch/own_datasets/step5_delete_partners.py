"""
Own datasets, step 5: random deletion (thesis, Appendix A, step 5), the deletion step of DBP2.0 (S2.2).

The dense pool of step 4 is split at random into three disjoint groups: matchable pairs (kept), group A (the
partner on the other side is deleted, the EN entity becomes dangling) and group B (the EN partner is deleted, the
other-side entity becomes dangling), with |group| = N * r / (1 - r) so that the dangling share of each side is r.
Only the triples whose two ends survive are kept.

Isolation protection (greedy cover): deleting a partner can leave another kept entity with no triple. Such an
entity is fixed by moving a neighbouring pair whose entity on its side was deleted (group B for an EN entity,
group A for an other-side entity) to the matchable group, so that entity comes back. Each side is covered with
as few moves as possible: while some isolated entity is uncovered, the candidate pair that fixes the most of
them is moved; ties go to the fewest edges, then to the URI (--no-greedy=1 turns the protection off). Every
choice has a full tie-break, so the result does not depend on the order in which Python visits a set: every
run gives the same files. Each move takes one pair from a dangling group to the matchable one, so the realised
matchable count ends slightly above the target and the realised shares slightly below the declared ones; both
are printed.

Input : data/raw/general_ids_<lang>/dbp2_dense_pool_<tag>.tsv (step 4), prefiltered_rel_triples_{en,<lang>}.tsv
Output: data/raw/general_ids_<lang>/dbp2_dangling_<tag>_{ent_links,entities_en,entities_<lang>,rel_triples_en,
        rel_triples_<lang>}.tsv, read by steps 6 and 7

Usage (same target, ratios and tag as step 4):
    python3 step5_delete_partners.py --lang=it|fr|ja --target-matchable=15000 \\
        --en-unaligned-ratio=0.30 --it-unaligned-ratio=0.30 \\
        --dense-pool-file=dbp2_dense_pool_15000_sym30.tsv --tag=15000_sym30
"""

import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

RANDOM_SEED = 42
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


def save_lines(items, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(item + "\n")


def group_size(target_matchable, unaligned_ratio):
    """|group| / (|group| + N) == ratio."""
    return round(target_matchable * unaligned_ratio / (1 - unaligned_ratio))


def build_adjacency(triples, candidates):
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


def greedy_prune(pool_pairs, N, A_n, B_n, adj_en, adj_it, en_all, it_all, seed=RANDOM_SEED):
    """Random split into aligned/A/B, then the isolation protection (greedy cover, see the module docstring) for
    every kept entity, matchable or dangling, that the deletion leaves without a triple. Returns (label dict
    {(en,it): 'aligned'|'A'|'B'}, n_rescues, n_rounds)."""
    rng = random.Random(seed)
    shuffled = pool_pairs[:]
    rng.shuffle(shuffled)

    label = {}
    for pair in shuffled[:N]:
        label[pair] = "aligned"
    for pair in shuffled[N:N + A_n]:
        label[pair] = "A"
    for pair in shuffled[N + A_n:N + A_n + B_n]:
        label[pair] = "B"

    en_of_pair = {e: (e, i) for (e, i) in label}
    it_of_pair = {i: (e, i) for (e, i) in label}

    def edge_count(adj, node, universe):
        return sum(1 for x in adj.get(node, []) if x in universe)

    rescues = 0
    round_num = 0
    while True:
        round_num += 1
        en_survive = {e for (e, i), lab in label.items() if lab in ("aligned", "A")}
        it_survive = {i for (e, i), lab in label.items() if lab in ("aligned", "B")}
        deg_en, deg_it = degree_of(adj_en, adj_it, en_survive, it_survive)
        iso_en = [e for e in en_survive if deg_en[e] == 0]
        iso_it = [i for i in it_survive if deg_it[i] == 0]
        if not iso_en and not iso_it:
            return label, rescues, round_num

        # Greedy cover, each side on its own: an isolated EN entity is fixed only by moving a B pair among its
        # neighbours to the matchable group (its EN entity comes back), an isolated other-side entity only by an A
        # pair. Move the candidate that fixes the most still-uncovered isolated entities; ties: fewest edges, then
        # URI. The key is total, so no choice depends on the order of the sets above.
        did_rescue = False
        for iso, adj, of_pair, deleted_lab, universe in ((iso_en, adj_en, en_of_pair, "B", en_all),
                                                         (iso_it, adj_it, it_of_pair, "A", it_all)):
            covers = defaultdict(set)
            for x in iso:
                for n in adj.get(x, []):
                    if n in of_pair and label[of_pair[n]] == deleted_lab:
                        covers[n].add(x)
            uncovered = set().union(*covers.values()) if covers else set()
            while uncovered:
                best = min(covers, key=lambda n: (-len(covers[n] & uncovered), edge_count(adj, n, universe), n))
                label[of_pair[best]] = "aligned"
                uncovered -= covers.pop(best)
                rescues += 1
                did_rescue = True

        if not did_rescue:
            orphans = len(iso_en) + len(iso_it)
            print(f"  WARNING: {orphans} isolated entities left with no neighbour that can be brought back "
                  f"(none of their neighbours is a deleted partner), not fixable by this mechanism.")
            return label, rescues, round_num


if __name__ == "__main__":
    flags_kv = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    KNOWN_FLAGS = {"target-matchable", "en-unaligned-ratio", "it-unaligned-ratio", "dense-pool-file",
                   "no-greedy", "tag", "lang"}
    unknown = sorted(set(flags_kv) - KNOWN_FLAGS)
    if unknown:
        sys.exit(f"Unknown flag(s): {', '.join('--' + f for f in unknown)}\n"
                 f"Known: {', '.join('--' + f for f in sorted(KNOWN_FLAGS))}")

    target_matchable = int(flags_kv.get("target-matchable", 15000))
    en_ratio = float(flags_kv.get("en-unaligned-ratio", EN_UNALIGNED_RATIO_DEFAULT))
    it_ratio = float(flags_kv.get("it-unaligned-ratio", IT_UNALIGNED_RATIO_DEFAULT))
    use_greedy = "no-greedy" not in flags_kv

    # --lang (it default, fr, ja), same meaning as in step4;
    # pass the same value to both.
    lang = flags_kv.get("lang", "it")
    if lang not in ("it", "fr", "ja"):
        sys.exit(f"--lang must be it, fr or ja, got {lang!r}")
    base_dir = Path(__file__).resolve().parent.parent.parent
    data_dir = base_dir / "data" / "raw" / f"general_ids_{lang}"

    # Default dense-pool filename mirrors step4's own suffix convention
    # (tag if given, else target_matchable): run both scripts with the same --tag and this resolves with no
    # extra flag.
    suffix = f"_{flags_kv['tag']}" if "tag" in flags_kv else f"_{target_matchable}"
    dense_pool_arg = flags_kv.get("dense-pool-file")
    if dense_pool_arg:
        dense_pool_path = Path(dense_pool_arg)
        if not dense_pool_path.is_absolute() and "/" not in dense_pool_arg:
            dense_pool_path = data_dir / dense_pool_arg
    else:
        dense_pool_path = data_dir / f"dbp2_dense_pool{suffix}.tsv"

    pool_pairs = load_tsv(dense_pool_path)
    print(f"Dense pool: {len(pool_pairs)} pairs from {dense_pool_path}")

    A_n = group_size(target_matchable, en_ratio)
    B_n = group_size(target_matchable, it_ratio)
    S_expected = target_matchable + A_n + B_n
    print(f"target_matchable={target_matchable}  groupA(EN dangling)={A_n}  groupB(other-side dangling)={B_n}  "
          f"S expected={S_expected}")
    # step 4 can land a few pairs below the exact target (see its own note): a shortfall of at most 0.5% is
    # absorbed by the matchable group, a larger one (wrong tag, wrong ratios, step 4 not run) stops the run.
    shortfall = S_expected - len(pool_pairs)
    if shortfall > 0:
        tolerance = max(5, round(0.005 * S_expected))
        if shortfall > tolerance:
            sys.exit(f"The dense pool ({len(pool_pairs)} pairs) is smaller than the shares require "
                      f"({S_expected}, short by {shortfall}, beyond the tolerance of {tolerance}): rerun step 4 "
                      f"with the same --target-matchable and shares.")
        print(f"  note: the pool has {shortfall} pairs fewer than expected ({S_expected}), within the "
              f"tolerance ({tolerance}); the matchable group shrinks by as many pairs, groups A and B "
              f"keep their sizes.")
        target_matchable -= shortfall
        S_expected = len(pool_pairs)
    elif shortfall < 0:
        print(f"  note: the pool has {-shortfall} pairs more than needed (the extra ones are not used).")

    rel_en = load_tsv(data_dir / "prefiltered_rel_triples_en.tsv")
    rel_it = load_tsv(data_dir / f"prefiltered_rel_triples_{lang}.tsv")
    en_all = {e for e, i in pool_pairs}
    it_all = {i for e, i in pool_pairs}
    adj_en = build_adjacency(rel_en, en_all)
    adj_it = build_adjacency(rel_it, it_all)

    pool_used = pool_pairs[:S_expected]
    if use_greedy:
        print("\nRandom deletion with isolation protection (greedy cover)...")
        label, rescues, rounds = greedy_prune(pool_used, target_matchable, A_n, B_n, adj_en, adj_it,
                                               en_all, it_all)
        print(f"  {rounds} rounds, {rescues} pairs moved back to the matchable group.")
    else:
        print("\nRandom deletion WITHOUT isolation protection (--no-greedy): isolated entities expected.")
        rng = random.Random(RANDOM_SEED)
        shuffled = pool_used[:]
        rng.shuffle(shuffled)
        label = {}
        for pair in shuffled[:target_matchable]:
            label[pair] = "aligned"
        for pair in shuffled[target_matchable:target_matchable + A_n]:
            label[pair] = "A"
        for pair in shuffled[target_matchable + A_n:target_matchable + A_n + B_n]:
            label[pair] = "B"

    aligned = [p for p, l in label.items() if l == "aligned"]
    group_a = [p for p, l in label.items() if l == "A"]
    group_b = [p for p, l in label.items() if l == "B"]
    print(f"\nResult: matchable={len(aligned)} (target {target_matchable}, {len(aligned)-target_matchable:+d}), "
          f"groupA={len(group_a)} (target {A_n}, {len(group_a)-A_n:+d}), "
          f"groupB={len(group_b)} (target {B_n}, {len(group_b)-B_n:+d})")

    final_en = {e for e, i in aligned} | {e for e, i in group_a}
    final_it = {i for e, i in aligned} | {i for e, i in group_b}
    dangling_en = [e for e, i in group_a]
    dangling_it = [i for e, i in group_b]

    deg_en, deg_it = degree_of(adj_en, adj_it, final_en, final_it)
    iso_en = sum(1 for e in final_en if deg_en[e] == 0)
    iso_it = sum(1 for i in final_it if deg_it[i] == 0)
    realized_en = len(dangling_en) / len(final_en)
    realized_it = len(dangling_it) / len(final_it)
    print(f"Final entities: EN={len(final_en)} ({len(dangling_en)} dangling + {len(aligned)} matchable), "
          f"other side={len(final_it)} ({len(dangling_it)} dangling + {len(aligned)} matchable)")
    print(f"Isolated left: EN={iso_en}  other side={iso_it}")
    print(f"Dangling share requested: EN={en_ratio:.4f} other side={it_ratio:.4f}")
    print(f"Dangling share obtained:  EN={realized_en:.4f} other side={realized_it:.4f} "
          f"(the difference comes from the pairs moved back by the isolation protection)\n")

    rel_triples_en = [t for t in rel_en if t[0] in final_en and t[2] in final_en]
    rel_triples_it = [t for t in rel_it if t[0] in final_it and t[2] in final_it]
    avg_deg_en = 2 * len(rel_triples_en) / len(final_en) if final_en else 0
    avg_deg_it = 2 * len(rel_triples_it) / len(final_it) if final_it else 0
    print(f"Final triples: {len(rel_triples_en)} EN (mean degree {avg_deg_en:.2f}), "
          f"{len(rel_triples_it)} other side (mean degree {avg_deg_it:.2f}).\n")

    save_tsv(aligned, data_dir / f"dbp2_dangling{suffix}_ent_links.tsv")
    save_lines(dangling_en, data_dir / f"dbp2_dangling{suffix}_entities_en.tsv")
    save_lines(dangling_it, data_dir / f"dbp2_dangling{suffix}_entities_{lang}.tsv")
    save_tsv(rel_triples_en, data_dir / f"dbp2_dangling{suffix}_rel_triples_en.tsv")
    save_tsv(rel_triples_it, data_dir / f"dbp2_dangling{suffix}_rel_triples_{lang}.tsv")
    print(f"Written dbp2_dangling{suffix}_ent_links.tsv, dbp2_dangling{suffix}_entities_en/{lang}.tsv, "
          f"dbp2_dangling{suffix}_rel_triples_en/{lang}.tsv in {data_dir}/\n"
          f"Next: step6_fetch_attributes.py {suffix.lstrip('_')} and step7_build_dataset.py {suffix.lstrip('_')}.")
