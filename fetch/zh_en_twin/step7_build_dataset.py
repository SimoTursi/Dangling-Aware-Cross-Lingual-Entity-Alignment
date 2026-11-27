"""ZH-EN twin, step 7: the dataset folder and the splits (thesis, Appendix A, twin step 7).

Same layout and orientation as dbp2_official_ZH_EN_openea_dataset: KG1 = ZH, KG2 = EN, so the gold links have the
ZH entity first. A matchable entity left without a relation triple is kept (it is in the gold links); a dangling
one is dropped, and so are its attributes. The splits are written by the split writers of the own datasets
(fetch/own_datasets/step7_build_dataset.py): 532_5fold/1..5, five independent 30/20/50 splits of the links
(seeds 42 to 46), and dangling_split/{train,valid,test}_{1,2}, one 30/20/50 split per side.
Names: the entity URIs (zh.dbpedia.org/resource/<title>, dbpedia.org/resource/<title>), as in every other dataset.

Input : data/raw/zh_en_twin/prefiltered_*.tsv (step 3), selection_*.tsv (steps 4 and 5), attr_triples_*.tsv (step 6)
Output: data/datasets/dbp2_twin_ZH_EN_openea_dataset/ (rel_triples_1/2, attr_triples_1/2, ent_links,
        dangling_entities_1/2, 532_5fold/, dangling_split/, split_info.txt)

Usage (CPU node, 16 GB):
    python3 fetch/zh_en_twin/step7_build_dataset.py
"""
import importlib.util
import shutil
import sys

from twin_common import ATTR_FILES, BASE, OUT, dataset_parts, load_graph, load_selection, load_tsv

# the split writers of the own datasets (same ratios and seeds, nothing duplicated)
_spec = importlib.util.spec_from_file_location("own_step7", BASE / "fetch" / "own_datasets" / "step7_build_dataset.py")
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)


def main():
    core, tz, te = load_graph()
    sel = load_selection(core)
    rel1, rel2, has1, has2, links, dang1, dang2 = dataset_parts(core, tz, te, sel)
    print(f"matchable {len(links)} (without a relation triple: ZH {sum(z not in has1 for z, _ in links)}, "
          f"EN {sum(e not in has2 for _, e in links)})")
    print(f"dangling written: ZH {len(dang1)} of {len(sel['zdang'])}, EN {len(dang2)} of {len(sel['edang'])} "
          f"(the rest has no relation triple)")
    ents1 = {z for z, _ in links} | set(dang1)
    ents2 = {e for _, e in links} | set(dang2)
    attr1 = [t for t in load_tsv(ATTR_FILES["zh"]) if t[0] in ents1]
    attr2 = [t for t in load_tsv(ATTR_FILES["en"]) if t[0] in ents2]
    print(f"attributes: ZH {len(attr1)} triples on {len({t[0] for t in attr1})} entities | "
          f"EN {len(attr2)} on {len({t[0] for t in attr2})} entities")

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    ref.save_tsv(rel1, OUT / "rel_triples_1")
    ref.save_tsv(rel2, OUT / "rel_triples_2")
    ref.save_tsv(attr1, OUT / "attr_triples_1")
    ref.save_tsv(attr2, OUT / "attr_triples_2")
    ref.save_tsv(links, OUT / "ent_links")
    ref.save_lines(dang1, OUT / "dangling_entities_1")
    ref.save_lines(dang2, OUT / "dangling_entities_2")
    print("link folds (532_5fold)...")
    ref.build_5fold_splits(links, OUT, "532_5fold")
    print("dangling split...")
    ref.build_dangling_split(dang1, ref.RANDOM_SEED, OUT, "1")
    ref.build_dangling_split(dang2, ref.RANDOM_SEED + 1, OUT, "2")
    (OUT / "split_info.txt").write_text(
        "ZH-EN twin of the official DBP2.0 (fetch/zh_en_twin), DBpedia 2016-10, with names (URIs) and attributes\n"
        "532_5fold/ : 30% train / 20% valid / 50% test of the matchable pairs, 5 independent splits (seeds 42 to 46)\n"
        "dangling_split/ : 30/20/50 of the dangling entities, one split\n"
        "_1 = KG1 (ZH), _2 = KG2 (EN), i.e. column 1 / column 2 of the links\n"
        "Attributes: unmapped infobox literals on both sides.\n", encoding="utf-8")
    print(f"done: {OUT}")


if __name__ == "__main__":
    sys.exit(main())
