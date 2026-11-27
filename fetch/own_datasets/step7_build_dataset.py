"""
Own datasets, step 7: the dataset folder and the splits (thesis, Appendix A, step 7).

Writes the dataset of steps 5 and 6 in the layout of DBP2.0 (KG1 = EN, KG2 = <lang>):
  rel_triples_1/2, attr_triples_1/2   relation and attribute triples of each side
  ent_links                           the gold links (EN entity first)
  dangling_entities_1/2               the entities of each side with no counterpart
  532_5fold/1..5/{train,valid,test}_links
                                      five independent 30/20/50 splits of the links (seeds 42 to 46); 30/20/50
                                      is the ratio of DBP2.0 for both links and dangling entities
  dangling_split/{train,valid,test}_{1,2}
                                      one 30/20/50 split of the dangling entities per side (seeds 42 and 43)
  split_info.txt                      the ratios and the side naming

Input : data/raw/general_ids_<lang>/dbp2_dangling_<target>_*.tsv (steps 5 and 6)
Output: data/datasets/general_EN_<LANG>_dbp2_dangling_<target>_openea_dataset/

Usage:
    python3 fetch/own_datasets/step7_build_dataset.py <target> --lang=it|fr|ja
    (<target> = the tag of steps 4 to 6, e.g. 15000_sym30)
"""

import csv
import random
import shutil
import sys
from pathlib import Path

RANDOM_SEED = 42
N_FOLDS = 5
LINK_TRAIN_FRACTION = 0.3   # links: 30/20/50, the same ratio as the dangling split (DBP2.0 README)
LINK_VALID_FRACTION = 0.2
DANGLING_TRAIN_FRACTION = 0.3
DANGLING_VALID_FRACTION = 0.2  # remainder (0.5) is test


def load_tsv(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return [row for row in csv.reader(f, delimiter="\t")]


def save_tsv(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerows(rows)


def load_lines(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def save_lines(items, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(item + "\n")


def build_5fold_splits(pairs, out_dir: Path, fold_dir_name="532_5fold"):
    """Five independent 30/20/50 splits of the links, one per fold, each with its own seed (RANDOM_SEED + fold
    index). Not a k-fold rotation: a pair can be in the test set of more than one fold."""
    for i in range(N_FOLDS):
        shuffled = list(pairs)
        random.Random(RANDOM_SEED + i).shuffle(shuffled)
        n = len(shuffled)
        n_train = round(n * LINK_TRAIN_FRACTION)
        n_valid = round(n * LINK_VALID_FRACTION)
        train = shuffled[:n_train]
        valid = shuffled[n_train:n_train + n_valid]
        test = shuffled[n_train + n_valid:]

        fold_dir = out_dir / fold_dir_name / str(i + 1)
        save_tsv(train, fold_dir / "train_links")
        save_tsv(valid, fold_dir / "valid_links")
        save_tsv(test, fold_dir / "test_links")
        print(f"  fold {i + 1}: train={len(train)}, valid={len(valid)}, test={len(test)} "
              f"(total={len(train) + len(valid) + len(test)})")


def build_dangling_split(entities, seed, out_dir: Path, side_label):
    shuffled = list(entities)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_train = round(n * DANGLING_TRAIN_FRACTION)
    n_valid = round(n * DANGLING_VALID_FRACTION)
    train = shuffled[:n_train]
    valid = shuffled[n_train:n_train + n_valid]
    test = shuffled[n_train + n_valid:]
    save_lines(train, out_dir / "dangling_split" / f"train_{side_label}")
    save_lines(valid, out_dir / "dangling_split" / f"valid_{side_label}")
    save_lines(test, out_dir / "dangling_split" / f"test_{side_label}")
    print(f"  {side_label}: train={len(train)}, valid={len(valid)}, test={len(test)} (total={n})")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags_kv = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    if len(args) != 1 or set(flags_kv) - {"lang"}:
        sys.exit("Usage: python3 step7_build_dataset.py <target> [--lang=it|fr|ja]\n"
                  "  <target> = the tag of steps 4 to 6, e.g. 15000_sym30.")
    target_matchable = args[0]
    suffix = f"_{target_matchable}"
    lang = flags_kv.get("lang", "it")
    if lang not in ("it", "fr", "ja"):
        sys.exit(f"--lang must be it, fr or ja, got {lang!r}")

    base_dir = Path(__file__).resolve().parent.parent.parent
    data_dir = base_dir / "data" / "raw" / f"general_ids_{lang}"
    out_dir = (base_dir / "data" / "datasets"
               / f"general_EN_{lang.upper()}_dbp2_dangling_{target_matchable}_openea_dataset")

    ent_links = load_tsv(data_dir / f"dbp2_dangling{suffix}_ent_links.tsv")
    dangling_en = load_lines(data_dir / f"dbp2_dangling{suffix}_entities_en.tsv")
    dangling_it = load_lines(data_dir / f"dbp2_dangling{suffix}_entities_{lang}.tsv")
    rel_triples_en = load_tsv(data_dir / f"dbp2_dangling{suffix}_rel_triples_en.tsv")
    rel_triples_it = load_tsv(data_dir / f"dbp2_dangling{suffix}_rel_triples_{lang}.tsv")
    attr_triples_en = load_tsv(data_dir / f"dbp2_dangling{suffix}_attr_triples_en.tsv")
    attr_triples_it = load_tsv(data_dir / f"dbp2_dangling{suffix}_attr_triples_{lang}.tsv")

    print(f"Loaded: {len(ent_links)} matchable pairs, {len(dangling_en)} EN-dangling, "
          f"{len(dangling_it)} IT-dangling.\n")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    save_tsv(rel_triples_en, out_dir / "rel_triples_1")
    save_tsv(rel_triples_it, out_dir / "rel_triples_2")
    save_tsv(attr_triples_en, out_dir / "attr_triples_1")
    save_tsv(attr_triples_it, out_dir / "attr_triples_2")
    save_tsv(ent_links, out_dir / "ent_links")
    save_lines(dangling_en, out_dir / "dangling_entities_1")
    save_lines(dangling_it, out_dir / "dangling_entities_2")
    print(f"Wrote rel_triples_1/2, attr_triples_1/2, ent_links, dangling_entities_1/2 to {out_dir}\n")

    fold_dir_name = "532_5fold"   # 30/20/50, the ratio of DBP2.0 for both links and dangling entities
    print(f"Building {fold_dir_name}/ splits (matchable pairs only)...")
    build_5fold_splits(ent_links, out_dir, fold_dir_name)

    with open(out_dir / "split_info.txt", "w", encoding="utf-8") as f:
        f.write(
            "Split ratios for this dataset\n"
            "=============================\n"
            f"{fold_dir_name}/       : {LINK_TRAIN_FRACTION:.0%} train / {LINK_VALID_FRACTION:.0%} valid / "
            f"{1 - LINK_TRAIN_FRACTION - LINK_VALID_FRACTION:.0%} test  (matchable pairs)\n"
            f"dangling_split/  : {DANGLING_TRAIN_FRACTION:.0%} train / {DANGLING_VALID_FRACTION:.0%} valid / "
            f"{1 - DANGLING_TRAIN_FRACTION - DANGLING_VALID_FRACTION:.0%} test  (dangling entities)\n"
            "\n"
            "dangling_split files are named by side: _1 = EN (column 1 of the links),\n"
            f"_2 = {lang.upper()}.\n"
        )
    print("Wrote split_info.txt.")

    print("\nBuilding dangling_split/ (DBP2.0's 30/20/50, one split, not 5-fold)...")
    build_dangling_split(dangling_en, RANDOM_SEED, out_dir, "1")
    build_dangling_split(dangling_it, RANDOM_SEED + 1, out_dir, "2")

    print(f"\nDone. Dataset assembled at {out_dir}")
