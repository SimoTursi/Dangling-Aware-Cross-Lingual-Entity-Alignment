"""
Download from the GitHub releases of the public repository
(https://github.com/SimoTursi/Dangling-Aware-Cross-Lingual-Entity-Alignment/releases):

  datasets    release `datasets`: the nine datasets of the thesis, one `.tar.gz` per dataset, extracted into
              data/datasets/ (checked against fetch/datasets.md5)
  embeddings  release `embeddings`: the outputs of Stages 1-2, the original `.npz` files, named
              <folder>_ce_fold<N>.npz and <folder>_segnn_fold<N>.npz, saved as
              logs/out/final_5fold/<folder>/fold<N>/{ce,segnn}_fold<N>.npz, where Stage 3 reads them
              (checked against fetch/embeddings.md5)

Usage (from the repository root):
    python3 fetch/download_data.py datasets                          # all nine
    python3 fetch/download_data.py datasets dbp2_twin_ZH_EN_openea_dataset
    python3 fetch/download_data.py embeddings                        # every dataset and fold
    python3 fetch/download_data.py embeddings EN-IT ZH-EN_twin       # some datasets, by folder name
"""
import hashlib
import re
import sys
import tarfile
import urllib.request
from pathlib import Path

REPO = "SimoTursi/Dangling-Aware-Cross-Lingual-Entity-Alignment"
FILE_URL = "https://github.com/{repo}/releases/download/{tag}/{name}"

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
CACHE = HERE / "cache"
DATASETS = BASE / "data" / "datasets"
EMBEDDINGS = BASE / "logs" / "out" / "final_5fold"
EMBED_NAME = re.compile(r"^(?P<folder>.+)_(?P<model>ce|segnn)_fold(?P<fold>[1-5])\.npz$")


def read_md5(path):
    """{file name: md5} from an md5sum listing."""
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            md5, name = line.split()
            out[name] = md5
    return out


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(tag, name, md5, dest):
    """Download one file of a release to `dest` unless it is already there with the right MD5."""
    if dest.exists() and md5_of(dest) == md5:
        print(f"  {name}: already present, md5 ok")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = FILE_URL.format(repo=REPO, tag=tag, name=name)
    print(f"  {name}: downloading {url}", flush=True)
    tmp = dest.with_name(dest.name + ".part")
    urllib.request.urlretrieve(url, tmp)
    got = md5_of(tmp)
    if got != md5:
        tmp.unlink()
        sys.exit(f"{name}: md5 {got}, expected {md5}; nothing kept, rerun to retry")
    tmp.rename(dest)


def get_datasets(wanted):
    md5s = read_md5(HERE / "datasets.md5")
    names = {n[:-len(".tar.gz")]: n for n in md5s}
    unknown = sorted(set(wanted) - set(names))
    if unknown:
        sys.exit(f"Unknown dataset(s): {', '.join(unknown)}\nKnown: {', '.join(sorted(names))}")
    for ds in wanted or sorted(names):
        archive = CACHE / "datasets" / names[ds]
        fetch("datasets", names[ds], md5s[names[ds]], archive)
        with tarfile.open(archive) as t:
            members = [m for m in t.getmembers()
                       if m.name.startswith(ds + "/") or m.name == ds]
            if any(".." in Path(m.name).parts or Path(m.name).is_absolute() for m in members):
                sys.exit(f"{names[ds]}: unexpected paths in the archive")
            DATASETS.mkdir(parents=True, exist_ok=True)
            t.extractall(DATASETS, members=members)
        print(f"  -> {DATASETS / ds}")


def get_embeddings(wanted):
    """Each file is saved straight where Stage 3 reads it (no copy in fetch/cache/: the files total about 21 GB)."""
    md5s = read_md5(HERE / "embeddings.md5")
    files = {}
    for name in md5s:
        m = EMBED_NAME.match(name)
        if not m:
            sys.exit(f"embeddings.md5: unexpected file name {name}")
        files[name] = m
    folders = sorted({m["folder"] for m in files.values()})
    unknown = sorted(set(wanted) - set(folders))
    if unknown:
        sys.exit(f"Unknown dataset folder(s): {', '.join(unknown)}\nKnown: {', '.join(folders)}")
    for name in sorted(files):
        m = files[name]
        if wanted and m["folder"] not in wanted:
            continue
        dest = EMBEDDINGS / m["folder"] / f"fold{m['fold']}" / f"{m['model']}_fold{m['fold']}.npz"
        fetch("embeddings", name, md5s[name], dest)
        print(f"  -> {dest}")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("datasets", "embeddings"):
        sys.exit(__doc__)
    (get_datasets if sys.argv[1] == "datasets" else get_embeddings)(sys.argv[2:])
