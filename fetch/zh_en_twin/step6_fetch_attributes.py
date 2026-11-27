"""ZH-EN twin, step 6: attributes (thesis, Appendix A, twin step 6).

The literal triples of infobox_properties_zh and infobox_properties_en (2016-10, the raw infobox on both sides,
because ZH has no mapped dump; the DBP2.0 paper also uses the unmapped Infobox Data) are read for every entity
kept by step 5, matchable and dangling. The page identifiers (wikiPageID, wikiPageRevisionID) are dropped.

Input : data/raw/zh_en_twin/prefiltered_links.tsv (step 3), selection_*.tsv (steps 4 and 5);
        the two infobox dumps in fetch/cache (downloaded if missing)
Output: data/raw/zh_en_twin/attr_triples_zh.tsv, attr_triples_en.tsv (in dump order)

Usage (CPU node, about 10 minutes):
    python3 fetch/zh_en_twin/step6_fetch_attributes.py
"""
import bz2
import re
import sys

from twin_common import ATTR_FILES, GRAPH_FILES, cached_dump, load_selection, load_tsv, save_tsv

BLACKLIST = {"http://dbpedia.org/property/wikiPageID", "http://dbpedia.org/property/wikiPageRevisionID",
             "http://zh.dbpedia.org/property/wikiPageID", "http://zh.dbpedia.org/property/wikiPageRevisionID"}
LITERAL = re.compile(r'^<([^>]*)>\s+<([^>]*)>\s+"((?:[^"\\]|\\.)*)"(?:\^\^<[^>]*>|@[a-zA-Z-]+)?\s*\.\s*$')


def literals(path, wanted):
    out = []
    with bz2.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("<"):
                continue
            m = LITERAL.match(line)
            if not m:
                continue
            s, p, o = m.groups()
            if s in wanted and p not in BLACKLIST:
                out.append((s, p, o.replace('\\"', '"').replace("\\\\", "\\")))
    return out


def main():
    core = load_tsv(GRAPH_FILES["pairs"])
    sel = load_selection(core)
    zh = {core[i][0] for i in sel["match"] + sel["zdang"]}
    en = {core[i][1] for i in sel["match"] + sel["edang"]}
    attr_zh = literals(cached_dump("zh", "infobox_properties_zh.ttl.bz2"), zh)
    attr_en = literals(cached_dump("en", "infobox_properties_en.ttl.bz2"), en)
    save_tsv(attr_zh, ATTR_FILES["zh"])
    save_tsv(attr_en, ATTR_FILES["en"])
    print(f"ZH {len(attr_zh)} attribute triples on {len({t[0] for t in attr_zh})} entities | "
          f"EN {len(attr_en)} on {len({t[0] for t in attr_en})} entities; saved to {ATTR_FILES['zh'].parent}")


if __name__ == "__main__":
    sys.exit(main())
