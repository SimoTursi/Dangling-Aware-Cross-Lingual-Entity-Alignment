"""
Own datasets, step 2: the closed graph (thesis, Appendix A, step 2).

A relation triple (s, p, o) of mappingbased_objects_{en,<lang>} (DBpedia 2016-10) is kept only if both s
and o belong to a pair of the step 1 pool, so every node of the graph has a counterpart. Structural
predicates (sameAs, wikiPage*, rdf:type, dct:subject) are dropped. Entities left with no triple stay in
the pool; step 3 removes them.

Input : data/raw/general_ids_<lang>/full_alignment_pool.tsv (step 1)
        fetch/cache/mappingbased_objects_{en,<lang>}.ttl.bz2 (downloaded if missing)
Output: data/raw/general_ids_<lang>/closed_rel_triples_en.tsv, closed_rel_triples_<lang>.tsv,
        closed_alignment.tsv

Usage:
    python3 fetch/own_datasets/step2_build_closed_graph.py --lang=it|fr|ja
"""

import bz2
import csv
import re
import sys
from pathlib import Path
from urllib.request import urlretrieve

LANGS = ("it", "fr", "ja")
DUMP_CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
DUMP_URL = "https://downloads.dbpedia.org/2016-10/core-i18n/{lang}/mappingbased_objects_{lang}.ttl.bz2"

PREDICATE_BLACKLIST = {
    "http://www.w3.org/2002/07/owl#sameAs",
    "http://dbpedia.org/ontology/wikiPageWikiLink",
    "http://dbpedia.org/ontology/wikiPageRedirects",
    "http://dbpedia.org/ontology/wikiPageDisambiguates",
    "http://dbpedia.org/ontology/wikiPageExternalLink",
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#type",
    "http://purl.org/dc/terms/subject",
    "http://dbpedia.org/property/wikiPageUsesTemplate",
}

TRIPLE_LINE_RE = re.compile(r"^<([^>]*)>\s+<([^>]*)>\s+<([^>]*)>\s+\.\s*$")


def parse_lang(argv):
    flags_kv = dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    lang = flags_kv.get("lang", "it")
    if lang not in LANGS:
        sys.exit(f"--lang must be one of {', '.join(LANGS)}, got {lang!r}")
    return lang


def ensure_dump_downloaded(lang):
    path = DUMP_CACHE_DIR / f"mappingbased_objects_{lang}.ttl.bz2"
    if not path.exists():
        url = DUMP_URL.format(lang=lang)
        print(f"Downloading {lang.upper()} mappingbased_objects dump ({url})...")
        DUMP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        urlretrieve(url, path)
        print(f"  -> {lang.upper()} download complete.")
    return path


def load_pool(path: Path):
    en_uris, xx_uris = [], []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t"):
            en_uris.append(row[0])
            xx_uris.append(row[1])
    return en_uris, xx_uris


def closed_triples(dump_path, aligned_set, label):
    """Keep triple (s,p,o) only if s AND o are both in aligned_set."""
    triples = []
    with bz2.open(dump_path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("<"):
                continue
            match = TRIPLE_LINE_RE.match(line)
            if not match:
                continue
            s, p, o = match.groups()
            if p in PREDICATE_BLACKLIST:
                continue
            if s not in aligned_set or o not in aligned_set:
                continue
            triples.append((s, p, o))
    print(f"  [{label}] {len(triples)} closed triples (both endpoints in the aligned pool).")
    return triples


def save_triples(triples, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        for s, p, o in triples:
            writer.writerow([s, p, o])


def save_pairs(pairs, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        for en_uri, xx_uri in pairs:
            writer.writerow([en_uri, xx_uri])


def degree_of(triples):
    degree = {}
    for s, p, o in triples:
        degree[s] = degree.get(s, 0) + 1
        degree[o] = degree.get(o, 0) + 1
    return degree


if __name__ == "__main__":
    lang = parse_lang(sys.argv[1:])
    LL = lang.upper()
    en_dump = ensure_dump_downloaded("en")
    xx_dump = ensure_dump_downloaded(lang)

    base_dir = Path(__file__).resolve().parent.parent.parent
    out_dir = base_dir / "data" / "raw" / f"general_ids_{lang}"

    en_uris, xx_uris = load_pool(out_dir / "full_alignment_pool.tsv")
    print(f"Loaded {len(en_uris)} EN<->{LL} pairs from the full alignment pool.\n")

    aligned_en = set(en_uris)
    aligned_xx = set(xx_uris)

    print("Building closed EN relation graph (mappingbased_objects_en)...")
    en_triples = closed_triples(en_dump, aligned_en, "EN")

    print(f"Building closed {LL} relation graph (mappingbased_objects_{lang})...")
    xx_triples = closed_triples(xx_dump, aligned_xx, LL)

    save_triples(en_triples, out_dir / "closed_rel_triples_en.tsv")
    save_triples(xx_triples, out_dir / f"closed_rel_triples_{lang}.tsv")
    save_pairs(list(zip(en_uris, xx_uris)), out_dir / "closed_alignment.tsv")

    en_degree = degree_of(en_triples)
    xx_degree = degree_of(xx_triples)
    en_isolated = sum(1 for u in aligned_en if en_degree.get(u, 0) == 0)
    xx_isolated = sum(1 for u in aligned_xx if xx_degree.get(u, 0) == 0)
    print(f"\nClosed graph: {len(aligned_en)} EN entities ({en_isolated} isolated, degree=0), "
          f"{len(en_triples)} EN triples.")
    print(f"Closed graph: {len(aligned_xx)} {LL} entities ({xx_isolated} isolated, degree=0), "
          f"{len(xx_triples)} {LL} triples.")
    print(f"\nSaved to {out_dir}/")
