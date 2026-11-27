"""
Own datasets, step 6: attributes (thesis, Appendix A, step 6).

Reads the literal triples of infobox_properties_mapped_{en,<lang>} (DBpedia 2016-10, downloaded into fetch/cache/
if missing) for every entity kept by step 5, matchable and dangling; the page identifiers are dropped.

Input : data/raw/general_ids_<lang>/dbp2_dangling_<tag>_*.tsv (step 5)
Output: data/raw/general_ids_<lang>/dbp2_dangling_<tag>_attr_triples_{en,<lang>}.tsv, read by step 7

Usage:
    python3 step6_fetch_attributes.py <tag> --lang=it|fr|ja      (the tag of steps 4 and 5, e.g. 15000_sym30)
"""

import bz2
import csv
import re
import sys
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"

EN_DUMP_URL = "https://downloads.dbpedia.org/2016-10/core-i18n/en/infobox_properties_mapped_en.ttl.bz2"
EN_DUMP_PATH = CACHE_DIR / "infobox_properties_mapped_en.ttl.bz2"


# the non-EN side's dump, per --lang (it default, fr, ja). Same
# 2016-10 core-i18n file for every language (checked to exist for ja).
def other_dump(lang):
    name = f"infobox_properties_mapped_{lang}.ttl.bz2"
    return f"https://downloads.dbpedia.org/2016-10/core-i18n/{lang}/{name}", CACHE_DIR / name

PREDICATE_BLACKLIST = {
    "http://dbpedia.org/property/wikiPageID",
    "http://dbpedia.org/property/wikiPageRevisionID",
}

TRIPLE_LINE_RE = re.compile(
    r'^<([^>]*)>\s+<([^>]*)>\s+"((?:[^"\\]|\\.)*)"(?:\^\^<[^>]*>|@[a-zA-Z-]+)?\s*\.\s*$'
)


def unescape_literal(text):
    return text.replace('\\"', '"').replace("\\\\", "\\")


def ensure_dump_downloaded(url, path, label, size_hint):
    if path.exists():
        return
    import urllib.request
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"  [{label}] downloading 2016 infobox dump ({size_hint}, one-time)...")
    urllib.request.urlretrieve(url, path)


def fetch_attribute_triples(dump_path, wanted_uris, label):
    wanted = set(wanted_uris)
    triples = []
    print(f"  [{label}] scanning 2016 dump for {len(wanted)} entities...")
    with bz2.open(dump_path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("<"):
                continue
            match = TRIPLE_LINE_RE.match(line)
            if not match:
                continue
            s, p, o = match.groups()
            if s not in wanted:
                continue
            if p in PREDICATE_BLACKLIST:
                continue
            triples.append((s, p, unescape_literal(o)))
    return triples


def save_triples(triples, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        for s, p, o in triples:
            writer.writerow([s, p, o])


def load_lines(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_tsv(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return [row for row in csv.reader(f, delimiter="\t")]


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags_kv = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    if len(args) != 1 or set(flags_kv) - {"lang"}:
        sys.exit("Usage: python3 step6_fetch_attributes.py <target_matchable> [--lang=it|fr|ja]\n"
                  "  <target> = the tag of steps 4 and 5, e.g. 15000_sym30.")
    target_matchable = args[0]
    suffix = f"_{target_matchable}"
    lang = flags_kv.get("lang", "it")
    if lang not in ("it", "fr", "ja"):
        sys.exit(f"--lang must be it, fr or ja, got {lang!r}")
    IT_DUMP_URL, IT_DUMP_PATH = other_dump(lang)

    base_dir = Path(__file__).resolve().parent.parent.parent
    data_dir = base_dir / "data" / "raw" / f"general_ids_{lang}"

    ent_links = load_tsv(data_dir / f"dbp2_dangling{suffix}_ent_links.tsv")
    dangling_en = load_lines(data_dir / f"dbp2_dangling{suffix}_entities_en.tsv")
    dangling_it = load_lines(data_dir / f"dbp2_dangling{suffix}_entities_{lang}.tsv")

    en_uris = [row[0] for row in ent_links] + dangling_en
    it_uris = [row[1] for row in ent_links] + dangling_it
    print(f"Final entity sets: {len(en_uris)} EN ({len(ent_links)} matchable + {len(dangling_en)} dangling), "
          f"{len(it_uris)} IT ({len(ent_links)} matchable + {len(dangling_it)} dangling).\n")

    ensure_dump_downloaded(EN_DUMP_URL, EN_DUMP_PATH, "EN attrs", "~255MB")
    ensure_dump_downloaded(IT_DUMP_URL, IT_DUMP_PATH, "IT attrs", "~60MB")

    en_triples = fetch_attribute_triples(EN_DUMP_PATH, en_uris, "EN attrs")
    print(f"-> {len(en_triples)} EN attribute triples.\n")
    it_triples = fetch_attribute_triples(IT_DUMP_PATH, it_uris, "IT attrs")
    print(f"-> {len(it_triples)} IT attribute triples.\n")

    save_triples(en_triples, data_dir / f"dbp2_dangling{suffix}_attr_triples_en.tsv")
    save_triples(it_triples, data_dir / f"dbp2_dangling{suffix}_attr_triples_{lang}.tsv")
    print(f"Saved dbp2_dangling{suffix}_attr_triples_en/{lang}.tsv to {data_dir}/")
