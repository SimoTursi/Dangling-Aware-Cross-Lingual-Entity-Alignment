"""ZH-EN twin of the official DBP2.0: constants and intermediate files shared by step1 to step7. Thesis: Section 4.4,
Appendix A.2.

Every step reads the files of the steps before it from data/raw/zh_en_twin/ (tab-separated, no header) and writes its
own; the dumps (DBpedia 2016-10) are in fetch/cache/.
"""
import csv
import os
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
CACHE = HERE.parent / "cache"
# TWIN_RAW / TWIN_OUT redirect the intermediate files and the dataset folder, e.g. to rebuild the twin elsewhere
# and compare it with the existing one.
RAW = Path(os.environ.get("TWIN_RAW", BASE / "data" / "raw" / "zh_en_twin"))
OUT = Path(os.environ.get("TWIN_OUT", BASE / "data" / "datasets" / "dbp2_twin_ZH_EN_openea_dataset"))
DUMP_URL = "https://downloads.dbpedia.org/2016-10/core-i18n/{lang}/{name}"

ZH_NS = "http://zh.dbpedia.org/resource/"
EN_NS = "http://dbpedia.org/resource/"
TRIPLE = re.compile(rb"^<([^>]+)> <([^>]+)> <([^>]+)> \.$")

# Official DBP2.0 ZH-EN, Table 1 of the paper.
OFF = {"zh_entities": 84996, "zh_rel": 3706, "zh_triples": 286067,
       "en_entities": 118996, "en_rel": 3402, "en_triples": 586868, "aligned": 33183}

POOL_FILE = RAW / "alignment_pool.tsv"                                         # step 1
CLOSED_FILES = {"zh": RAW / "closed_rel_triples_zh.tsv", "en": RAW / "closed_rel_triples_en.tsv"}  # step 2
GRAPH_FILES = {"pairs": RAW / "prefiltered_links.tsv", "zh": RAW / "prefiltered_rel_triples_zh.tsv",
               "en": RAW / "prefiltered_rel_triples_en.tsv"}                   # step 3
SEL_FILES = {"match": RAW / "selection_links.tsv", "zdang": RAW / "selection_dangling_zh.tsv",
             "edang": RAW / "selection_dangling_en.tsv"}                       # steps 4 and 5
RNG_STATE_FILE = RAW / "selection_rng_state_after_step4.json"                  # step 4, read by step 5
ATTR_FILES = {"zh": RAW / "attr_triples_zh.tsv", "en": RAW / "attr_triples_en.tsv"}  # step 6


def cached_dump(lang, name):
    """Path of a DBpedia 2016-10 dump in fetch/cache, downloaded if missing."""
    path = CACHE / name
    if not path.exists():
        from urllib.request import urlretrieve
        url = DUMP_URL.format(lang=lang, name=name)
        print(f"Downloading {url}...", flush=True)
        CACHE.mkdir(parents=True, exist_ok=True)
        urlretrieve(url, path)
    return path


def save_tsv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f, delimiter="\t").writerows(rows)


def load_tsv(path):
    if not path.exists():
        raise SystemExit(f"Missing {path}: run the earlier steps of fetch/zh_en_twin first.")
    with open(path, "r", newline="", encoding="utf-8") as f:
        return [tuple(row) for row in csv.reader(f, delimiter="\t")]


def load_graph():
    """Graph of step 3: (core pairs as a list, in file order; ZH triples; EN triples), the triples as sorted lists
    without duplicates (the file order of step 3), never as sets: a set is visited in an order that changes from
    one Python process to the next, and the selection of step 5 must not depend on it."""
    core = load_tsv(GRAPH_FILES["pairs"])
    tz, te = sorted(set(load_tsv(GRAPH_FILES["zh"]))), sorted(set(load_tsv(GRAPH_FILES["en"])))
    print(f"closed graph loaded from {RAW}: {len(core)} links", flush=True)
    return core, tz, te


def load_matchable(core):
    """Step 4's matchable pairs as core indexes, in file order."""
    pair_ix = {tuple(p): i for i, p in enumerate(core)}
    return [pair_ix[tuple(r)] for r in load_tsv(SEL_FILES["match"])]


def load_selection(core):
    """{"match", "zdang", "edang"}: lists of core indexes, in file order (steps 4 and 5)."""
    zh_ix = {p[0]: i for i, p in enumerate(core)}
    en_ix = {p[1]: i for i, p in enumerate(core)}
    return {"match": load_matchable(core),
            "zdang": [zh_ix[r[0]] for r in load_tsv(SEL_FILES["zdang"])],
            "edang": [en_ix[r[0]] for r in load_tsv(SEL_FILES["edang"])]}


def neighbors(triples, keep):
    nb = defaultdict(set)
    for s, _, o in triples:
        if s in keep and o in keep:
            nb[s].add(o)
            nb[o].add(s)
    return nb


def evaluate(core, tz, te, match, zdang, edang, label):
    """Statistics of the dataset defined by three disjoint lists of core pair indexes, next to the official ones."""
    zkeep = {core[i][0] for i in match + zdang}
    ekeep = {core[i][1] for i in match + edang}
    tzk = [t for t in tz if t[0] in zkeep and t[2] in zkeep]
    tek = [t for t in te if t[0] in ekeep and t[2] in ekeep]
    nbz, nbe = neighbors(tzk, zkeep), neighbors(tek, ekeep)
    # pair id shared by the two sides of a matchable pair; dangling entities get unique ids
    zid = {core[i][0]: i for i in match}
    eid = {core[i][1]: i for i in match}
    ov = []
    for i in match:
        a = {zid.get(x, ("z", x)) for x in nbz.get(core[i][0], ())}
        b = {eid.get(x, ("e", x)) for x in nbe.get(core[i][1], ())}
        if a | b:
            ov.append(len(a & b) / len(a | b))
    for name, ents, tr, nb, rel_off, ent_off, tr_off in (
            ("ZH", zkeep, tzk, nbz, OFF["zh_rel"], OFF["zh_entities"], OFF["zh_triples"]),
            ("EN", ekeep, tek, nbe, OFF["en_rel"], OFF["en_entities"], OFF["en_triples"])):
        deg = sum(len(v) for v in nb.values()) / max(len(nb), 1)
        print(f"  {label} {name}: entities with a triple {len(nb)} of {len(ents)} (official {ent_off}) | "
              f"triples {len(tr)} (official {tr_off}) | relations {len({t[1] for t in tr})} (official {rel_off}) | "
              f"mean degree {deg:.2f} | no triple left {len(ents) - len(nb)}", flush=True)
    print(f"  {label} neighbor overlap of matchable pairs: {sum(ov) / len(ov):.3f}  ({len(ov)} pairs with a neighbor)", flush=True)


def dataset_parts(core, tz, te, sel):
    """Relation triples, links (in selection order) and written dangling entities of the twin, per side.

    A matchable entity is written even without a relation triple (it is in the gold links); a dangling one is not."""
    zkeep = {core[i][0] for i in sel["match"] + sel["zdang"]}
    ekeep = {core[i][1] for i in sel["match"] + sel["edang"]}
    rel1 = sorted(t for t in tz if t[0] in zkeep and t[2] in zkeep)
    rel2 = sorted(t for t in te if t[0] in ekeep and t[2] in ekeep)
    has1 = {x for t in rel1 for x in (t[0], t[2])}
    has2 = {x for t in rel2 for x in (t[0], t[2])}
    links = [core[i] for i in sel["match"]]
    dang1 = [core[i][0] for i in sel["zdang"] if core[i][0] in has1]
    dang2 = [core[i][1] for i in sel["edang"] if core[i][1] in has2]
    return rel1, rel2, has1, has2, links, dang1, dang2
