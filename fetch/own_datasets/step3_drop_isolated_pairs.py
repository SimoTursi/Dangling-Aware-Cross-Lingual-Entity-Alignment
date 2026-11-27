"""
Own datasets, step 3: drop isolated pairs (thesis, Appendix A, step 3).

A pair is kept only if both its entities have at least one triple in the closed graph of step 2; the
triples are then closed again on the kept entities.

Input : data/raw/general_ids_<lang>/closed_rel_triples_{en,<lang>}.tsv, closed_alignment.tsv (step 2)
Output: data/raw/general_ids_<lang>/prefiltered_rel_triples_{en,<lang>}.tsv, prefiltered_alignment.tsv

Usage:
    python3 fetch/own_datasets/step3_drop_isolated_pairs.py --lang=it|fr|ja
"""

import csv
import sys
from pathlib import Path

LANGS = ("it", "fr", "ja")
DEGREE_THRESHOLD = 1  # drop entities with degree < this on EITHER side


def parse_lang(argv):
    flags_kv = dict(a[2:].split("=", 1) for a in argv if a.startswith("--") and "=" in a)
    lang = flags_kv.get("lang", "it")
    if lang not in LANGS:
        sys.exit(f"--lang must be one of {', '.join(LANGS)}, got {lang!r}")
    return lang


def load_triples(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return [row for row in csv.reader(f, delimiter="\t")]


def degree_count(triples):
    deg = {}
    for s, p, o in triples:
        deg[s] = deg.get(s, 0) + 1
        deg[o] = deg.get(o, 0) + 1
    return deg


def save_tsv(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerows(rows)


if __name__ == "__main__":
    lang = parse_lang(sys.argv[1:])
    LL = lang.upper()
    base_dir = Path(__file__).resolve().parent.parent.parent
    data_dir = base_dir / "data" / "raw" / f"general_ids_{lang}"

    en_triples = load_triples(data_dir / "closed_rel_triples_en.tsv")
    xx_triples = load_triples(data_dir / f"closed_rel_triples_{lang}.tsv")
    pairs = load_triples(data_dir / "closed_alignment.tsv")
    print(f"Loaded {len(pairs)} pairs, {len(en_triples)} EN triples, {len(xx_triples)} {LL} triples.\n")

    en_deg = degree_count(en_triples)
    xx_deg = degree_count(xx_triples)

    kept_pairs = [(en, xx) for en, xx in pairs
                  if en_deg.get(en, 0) >= DEGREE_THRESHOLD and xx_deg.get(xx, 0) >= DEGREE_THRESHOLD]
    print(f"Kept {len(kept_pairs)}/{len(pairs)} pairs with degree>={DEGREE_THRESHOLD} on BOTH sides "
          f"(ratio to 15000 = {len(kept_pairs)/15000:.1f}x).\n")

    kept_en = {en for en, xx in kept_pairs}
    kept_xx = {xx for en, xx in kept_pairs}

    filtered_en_triples = [t for t in en_triples if t[0] in kept_en and t[2] in kept_en]
    filtered_xx_triples = [t for t in xx_triples if t[0] in kept_xx and t[2] in kept_xx]
    print(f"Filtered relation triples: {len(filtered_en_triples)} EN, {len(filtered_xx_triples)} {LL} "
          f"(re-closed after entity drop).")

    save_tsv(filtered_en_triples, data_dir / "prefiltered_rel_triples_en.tsv")
    save_tsv(filtered_xx_triples, data_dir / f"prefiltered_rel_triples_{lang}.tsv")
    save_tsv(kept_pairs, data_dir / "prefiltered_alignment.tsv")
    print(f"\nSaved to {data_dir}/")
