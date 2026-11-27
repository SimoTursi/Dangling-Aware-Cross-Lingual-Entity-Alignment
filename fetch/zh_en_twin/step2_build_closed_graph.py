"""ZH-EN twin, step 2: the closed graph (thesis, Appendix A, twin step 2).

An entity-to-entity triple is kept only if both its ends belong to a pair of step 1 (self loops dropped).
  ZH: infobox_properties_zh (the raw infobox: 2016-10 has no mapped ZH dump);
  EN: infobox_properties_en + mappingbased_objects_en (the infobox alone gives a graph too small for the
      official counts, thesis Appendix A.2, twin step 2).

Input : data/raw/zh_en_twin/alignment_pool.tsv (step 1); the three dumps in fetch/cache (downloaded if missing)
Output: data/raw/zh_en_twin/closed_rel_triples_zh.tsv, closed_rel_triples_en.tsv (sorted)

Usage (CPU node, 16 GB):
    python3 fetch/zh_en_twin/step2_build_closed_graph.py
"""
import bz2
import sys

from twin_common import CLOSED_FILES, EN_NS, POOL_FILE, TRIPLE, ZH_NS, cached_dump, load_tsv, save_tsv


def read_graph(path, ns, keep):
    """Entity-to-entity triples of a dump whose both ends are in `keep`."""
    triples = set()
    n = 0
    with bz2.open(path, "rb") as f:
        for line in f:
            m = TRIPLE.match(line.rstrip())
            if not m:
                continue
            s, p, o = (g.decode() for g in m.groups())
            if s in keep and o in keep and s != o and o.startswith(ns):
                triples.add((s, p, o))
            n += 1
    print(f"  {path.name}: {n} lines read, {len(triples)} entity-entity triples inside the ILL set", flush=True)
    return triples


def closed_graph(pairs):
    zkeep = {z for z, _ in pairs}
    ekeep = {e for _, e in pairs}
    tz = read_graph(cached_dump("zh", "infobox_properties_zh.ttl.bz2"), ZH_NS, zkeep)
    te = read_graph(cached_dump("en", "infobox_properties_en.ttl.bz2"), EN_NS, ekeep)
    te |= read_graph(cached_dump("en", "mappingbased_objects_en.ttl.bz2"), EN_NS, ekeep)
    return tz, te


def main():
    pairs = load_tsv(POOL_FILE)
    tz, te = closed_graph(pairs)
    save_tsv(sorted(tz), CLOSED_FILES["zh"])
    save_tsv(sorted(te), CLOSED_FILES["en"])
    print(f"closed graph: {len(pairs)} links | ZH triples {len(tz)} | EN triples {len(te)}; saved to {CLOSED_FILES['zh'].parent}")


if __name__ == "__main__":
    sys.exit(main())
