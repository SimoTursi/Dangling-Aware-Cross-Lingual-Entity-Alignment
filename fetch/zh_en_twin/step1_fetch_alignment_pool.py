"""ZH-EN twin, step 1: the alignment pool (thesis, Appendix A, twin step 1).

Reads interlanguage_links_zh (ZH -> EN, the direction the DBP2.0 paper reads) and keeps a link only if it is
one-to-one: a ZH entity linked to two EN entities, or an EN entity reached from two ZH ones, is dropped.

Input : fetch/cache/interlanguage_links_zh.ttl.bz2 (downloaded if missing)
Output: data/raw/zh_en_twin/alignment_pool.tsv  (zh_uri <TAB> en_uri)

Usage (CPU node):
    python3 fetch/zh_en_twin/step1_fetch_alignment_pool.py
"""
import bz2
import sys
from collections import defaultdict

from twin_common import EN_NS, POOL_FILE, TRIPLE, ZH_NS, cached_dump, save_tsv


def read_ill():
    """ZH resource -> EN resource from interlanguage_links_zh, kept only when one-to-one."""
    z2e = defaultdict(set)
    with bz2.open(cached_dump("zh", "interlanguage_links_zh.ttl.bz2"), "rb") as f:
        for line in f:
            m = TRIPLE.match(line.rstrip())
            if not m:
                continue
            s, _, o = (g.decode() for g in m.groups())
            if s.startswith(ZH_NS) and o.startswith(EN_NS):
                z2e[s].add(o)
    e2z = defaultdict(set)
    for z, es in z2e.items():
        for e in es:
            e2z[e].add(z)
    pairs = [(z, next(iter(es))) for z, es in z2e.items()
             if len(es) == 1 and len(e2z[next(iter(es))]) == 1]
    print(f"ILL: {len(z2e)} ZH entities with a link to EN; {len(pairs)} one-to-one pairs "
          f"({len(z2e) - len(pairs)} ZH entities dropped as ambiguous)", flush=True)
    return pairs


def main():
    pairs = read_ill()
    save_tsv(pairs, POOL_FILE)
    print(f"alignment pool saved to {POOL_FILE}")


if __name__ == "__main__":
    sys.exit(main())
