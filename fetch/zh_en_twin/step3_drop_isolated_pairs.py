"""ZH-EN twin, step 3: drop isolated pairs (thesis, Appendix A, twin step 3).

A pair whose ZH or EN entity has no triple left is removed with its triples, repeated until no pair changes
(step (1) of the DBP2.0 recipe, Sun et al., ACL 2021, S2.2). The result is the graph steps 4 and 5 choose from.

Input : data/raw/zh_en_twin/alignment_pool.tsv (step 1), closed_rel_triples_{zh,en}.tsv (step 2)
Output: data/raw/zh_en_twin/prefiltered_links.tsv (sorted; the order the selection of steps 4-5 refers to),
        prefiltered_rel_triples_zh.tsv, prefiltered_rel_triples_en.tsv (sorted)

Usage (CPU node, 16 GB):
    python3 fetch/zh_en_twin/step3_drop_isolated_pairs.py
"""
import sys

from twin_common import CLOSED_FILES, GRAPH_FILES, POOL_FILE, RAW, load_tsv, save_tsv


def peel(pairs, tz, te):
    """Drop pairs where either side has no triple left, until stable."""
    alive = set(pairs)
    while True:
        zs = {z for z, _ in alive}
        es = {e for _, e in alive}
        tz = {t for t in tz if t[0] in zs and t[2] in zs}
        te = {t for t in te if t[0] in es and t[2] in es}
        zdeg = {x for t in tz for x in (t[0], t[2])}
        edeg = {x for t in te for x in (t[0], t[2])}
        keep = {(z, e) for z, e in alive if z in zdeg and e in edeg}
        print(f"  peel round: {len(alive)} -> {len(keep)} pairs", flush=True)
        if len(keep) == len(alive):
            return alive, tz, te
        alive = keep


def main():
    pairs = load_tsv(POOL_FILE)
    tz, te = set(load_tsv(CLOSED_FILES["zh"])), set(load_tsv(CLOSED_FILES["en"]))
    core, tz, te = peel(pairs, tz, te)
    core = sorted(core)
    save_tsv(core, GRAPH_FILES["pairs"])
    save_tsv(sorted(tz), GRAPH_FILES["zh"])
    save_tsv(sorted(te), GRAPH_FILES["en"])
    print(f"graph without isolated pairs: {len(core)} links | ZH triples {len(tz)}, relations {len({t[1] for t in tz})} "
          f"| EN triples {len(te)}, relations {len({t[1] for t in te})}; saved to {RAW}")


if __name__ == "__main__":
    sys.exit(main())
