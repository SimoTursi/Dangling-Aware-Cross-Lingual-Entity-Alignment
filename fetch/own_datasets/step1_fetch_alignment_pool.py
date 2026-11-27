"""
Own datasets, step 1: the full EN-<lang> alignment pool (thesis, Appendix A, step 1).

Reads every owl:sameAs line from interlanguage_links_en (DBpedia 2016-10) whose object is a
<lang>.dbpedia.org resource, with no type or domain filter and no truncation, and keeps the first
link of each English entity.

Input : fetch/cache/interlanguage_links_en.ttl.bz2 (downloaded if missing, about 340 MB)
Output: data/raw/general_ids_<lang>/full_alignment_pool.tsv  (en_uri <TAB> xx_uri)

Usage:
    python3 fetch/own_datasets/step1_fetch_alignment_pool.py --lang=it|fr|ja
"""

import bz2
import csv
import re
import sys
from pathlib import Path
from urllib.request import urlretrieve

LANGS = ("it", "fr", "ja")
DUMP_CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
INTERLANG_URL = "https://downloads.dbpedia.org/2016-10/core-i18n/en/interlanguage_links_en.ttl.bz2"
INTERLANG_CACHE_PATH = DUMP_CACHE_DIR / "interlanguage_links_en.ttl.bz2"

SAME_AS_PREDICATE = "http://www.w3.org/2002/07/owl#sameAs"
TRIPLE_LINE_RE = re.compile(r"^<([^>]*)>\s+<([^>]*)>\s+<([^>]*)>\s+\.\s*$")


def parse_lang(argv):
    flags_kv = dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    lang = flags_kv.get("lang", "it")
    if lang not in LANGS:
        sys.exit(f"--lang must be one of {', '.join(LANGS)}, got {lang!r}")
    return lang


def find_all_sameas_pairs(dump_path, lang):
    prefix = f"http://{lang}.dbpedia.org/resource/"
    pairs = []
    with bz2.open(dump_path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("<"):
                continue
            match = TRIPLE_LINE_RE.match(line)
            if not match:
                continue
            s, p, o = match.groups()
            if p != SAME_AS_PREDICATE:
                continue
            if not o.startswith(prefix):
                continue
            pairs.append((s, o))
    return pairs


def save_pairs(pairs, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        for en_uri, xx_uri in pairs:
            writer.writerow([en_uri, xx_uri])


if __name__ == "__main__":
    lang = parse_lang(sys.argv[1:])
    LL = lang.upper()

    if not INTERLANG_CACHE_PATH.exists():
        print(f"Downloading {INTERLANG_URL} (about 340 MB)...")
        DUMP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        urlretrieve(INTERLANG_URL, INTERLANG_CACHE_PATH)
        print("Download complete.")

    print(f"Scanning the 2016 dump for the full EN<->{LL} sameAs pool (no truncation)...")
    pairs = find_all_sameas_pairs(INTERLANG_CACHE_PATH, lang)

    # An English entity may have more than one sameAs line to the same language: keep the first.
    seen = set()
    deduped = []
    for en_uri, xx_uri in pairs:
        if en_uri in seen:
            continue
        seen.add(en_uri)
        deduped.append((en_uri, xx_uri))
    pairs = deduped

    print(f"Found {len(pairs)} unique EN<->{LL} aligned pairs (full pool, no filtering).")

    out_path = (Path(__file__).resolve().parent.parent.parent / "data" / "raw" / f"general_ids_{lang}"
                / "full_alignment_pool.tsv")
    save_pairs(pairs, out_path)
    print(f"Saved to {out_path}")
