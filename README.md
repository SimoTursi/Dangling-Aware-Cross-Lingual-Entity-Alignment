# Dangling-Aware Cross-Lingual Entity Alignment with a Routed Large Language Model

Code of the bachelor's thesis of the same title (Simone Tursi, University of Calabria and The University of
Melbourne, 2026): Stages 3-7 of the pipeline, the nine datasets it is evaluated on, the scripts that built them,
and the outputs of Stages 1-2 for every dataset and fold.

The pipeline aligns the entities of two knowledge graphs in different languages when some entities have no
counterpart in the other graph (dangling entities). For every query entity it either returns its counterpart
or rejects it as dangling, and it is scored with the alignment precision, recall and F1 of DBP2.0 (Sun et al.,
ACL 2021), where an undetected dangling query and a wrongly rejected matchable query both count as errors.

## The pipeline

Seven stages per fold. Every file starts with a `Thesis:` line naming the sections it implements.
Stages 1-2 are not in this repository (section "Stages 1-2" below).

| stage | what it does | code | thesis |
|---|---|---|---|
| 1 | ContrastEA: entity names through a fine-tuned multilingual encoder (e5-base), plus the Background Ranking loss on the dangling entities | release `embeddings` | 3.5, 3.6 |
| 2 | SE-GNN: graph structure through a relational graph network, LaBSE names for the seed pairs, plus Background Ranking | release `embeddings` | 3.5, 3.7 |
| 3 | fusion: four ranking mechanisms and four detectors; the (mechanism, detector) pair is chosen on validation; top-25 shortlist of every query | `pipeline/stage3_fusion.py` | 5.3 |
| 4 | router: one logistic regression per side (accepted, rejected) predicts which answers are wrong; threshold at 90% coverage set on validation | `pipeline/stage4_router.py` | 5.4 |
| 5 | LLM: Rizzo Flow, run locally, picks one of the 25 candidates or NONE for every routed query | `pipeline/stage5_6_llm.py` | 5.5, App. C |
| 6 | one-to-one: a target claimed by several queries is kept by the one with the highest fused similarity | `pipeline/stage5_6_llm.py` | 5.6 |
| 7 | report: fusion, LLM, final P / R / F1, reject F1, Hits@1, oracle, over the five folds | `pipeline/stage7_report.py`, `stage7_summary.py` | 6.3, 7.1, 7.2 |

Each stage is one file. `stage3_fusion.py` also holds the queries and candidate pool of every split (thesis
6.1-6.2) and the metrics (6.3), which `stage5_6_llm.py` and `stage7_report.py` import from it; `stage5_6_llm.py`
holds the entity profiles shown to the LLM (5.5.2).

## Stages 1-2

Stages 1 and 2 are two existing models, designed by other authors:
- ContrastEA ("Cross-lingual Long-tailed Entity Alignment in Knowledge Graphs", anonymous submission under
  review at ICLR 2026), which aligns entities by their names;
- SE-GNN (Meng et al., 2025, arXiv 2503.20801), which aligns them by the graph structure.

What we changed: we added to the loss of both models the Background Ranking term of DBP2.0 (Sun et al., ACL 2021),
which keeps a training dangling entity at the same average distance from a random sample of entities of the other
graph, so that none of them is close, and we gave both the margin detector of DBP2.0 (thesis 3.5-3.7).

Why their code is not here: we reimplemented ContrastEA from its paper and SE-GNN from the authors' code, and
both share an evaluation module ported from OpenEA. Part of that code is not ours to relicense: the SE-GNN
repository has no licence, and OpenEA is under GPL-3.0, so neither can be released under the MIT licence of this
repository. To still let anyone rerun Stages 3-7 and check the results of the thesis, we release the outputs of
the two models instead:
the release
[`embeddings`](https://github.com/SimoTursi/Dangling-Aware-Cross-Lingual-Entity-Alignment/releases/tag/embeddings)
holds, for every dataset and fold, the two files Stage 3 reads, `ce_fold<N>.npz` and `segnn_fold<N>.npz`
(`uris`: the entity URIs, `embeds`: one vector per URI):
```bash
python3 fetch/download_data.py embeddings        # into logs/out/final_5fold/<folder>/fold<N>/, checked by MD5
```
The release holds the original files, not compressed or converted: they are the same files every result of the
thesis was computed from, one `<folder>_ce_fold<N>.npz` and one `<folder>_segnn_fold<N>.npz` per dataset and fold
(90 files, about 21 GB).

## Repository layout

```
fetch/
  download_data.py, datasets.md5   download the nine datasets from the release (checked by MD5)
  build_datasets.sh                build them from the DBpedia dumps instead
  own_datasets/step1..7            the eight own datasets (thesis 4.2-4.3, Appendix A.1)
  zh_en_twin/step1..7              the twin of the official DBP2.0 ZH-EN (thesis 4.4, Appendix A.2)
  download_data.py, embeddings.md5 download the outputs of Stages 1-2 from the release `embeddings`
pipeline/
  stage3_fusion.py .. stage7_*.py one file per stage
  run_pipeline.sh                  Stages 3-7 on one fold of one dataset
slurm/
  launch_pipeline.sh               the pipeline on the nine datasets, 5 folds each
  rizzo_build_llamacpp.sbatch      builds the llama.cpp runtime of Rizzo Flow where the prebuilt one does not run
requirements.txt
```

## Environment

- Python 3.12 and the pinned packages of `requirements.txt`, in a virtual environment at the repository root
  (the scripts call `venv/bin/python3`):
  ```bash
  python3.12 -m venv venv && venv/bin/pip install -r requirements.txt
  ```
- A Slurm cluster with a GPU node for the LLM stage. The thesis ran on Spartan (University of Melbourne) with one L40S per fold; the
  partitions (`#SBATCH --partition`) and the `module load` lines are Spartan's, adapt them to your cluster. Every
  script is run or submitted from the repository root.
- Rizzo Flow (https://github.com/Rizzo-AI-Academy/rizzo-flow), the LLM server of Stage 5, installed in
  `~/rizzo-flow` (or set `RIZZO_DIR`):
  ```bash
  git clone https://github.com/Rizzo-AI-Academy/rizzo-flow ~/rizzo-flow
  cd ~/rizzo-flow && uv sync --locked && uv run rizzo download
  ```
  Its prebuilt llama.cpp runtime needs GLIBC 2.38 and CUDA 13. Where these are missing (as on Spartan),
  `sbatch slurm/rizzo_build_llamacpp.sbatch` compiles the same llama.cpp commit with CUDA 12.8, and
  `run_pipeline.sh` uses that build (`RIZZO_LLAMA_DIR`).

## Data

The nine datasets are the release [`datasets`](https://github.com/SimoTursi/Dangling-Aware-Cross-Lingual-Entity-Alignment/releases/tag/datasets)
of this repository, one `.tar.gz` archive per dataset:
```bash
python3 fetch/download_data.py datasets      # into data/datasets/, each archive checked against fetch/datasets.md5
```

| dataset (folder in `data/datasets/`) | in the thesis |
|---|---|
| `general_EN_{IT,FR,JA}_dbp2_dangling_15000_sym30_openea_dataset` | EN-IT, EN-FR, EN-JA sym30: 30% dangling per side |
| `general_EN_FR_dbp2_dangling_15000_sym{10,50,70}_openea_dataset` | EN-FR with 10%, 50%, 70% dangling per side |
| `general_EN_{FR,JA}_dbp2_dangling_15000_dbp2match_openea_dataset` | EN-FR, EN-JA dbp2: the dangling shares of the official DBP2.0 |
| `dbp2_twin_ZH_EN_openea_dataset` | ZH-EN twin of the official DBP2.0 ZH-EN |

Each folder has the layout of DBP2.0: `rel_triples_{1,2}`, `attr_triples_{1,2}`, `ent_links`,
`dangling_entities_{1,2}`, five 30/20/50 train/valid/test splits of the links in `532_5fold/1..5/`, and one
30/20/50 split of the dangling entities in `dangling_split/`.

They were built from DBpedia 2016-10 by the scripts in `fetch/own_datasets/` and `fetch/zh_en_twin/` (one script
per step, Appendix A of the thesis). Rebuilding them is not needed; to do it, `bash fetch/build_datasets.sh`
(hours on a CPU node; the header of the script lists the settings of every dataset).

## Running

```bash
python3 fetch/download_data.py datasets
python3 fetch/download_data.py embeddings
bash slurm/launch_pipeline.sh                            # Stages 3-7, 5 folds, on the nine datasets
venv/bin/python3 pipeline/stage7_summary.py  # the result table, once the folds are done
```

`launch_pipeline.sh` is plain bash on the login node and only submits Slurm jobs: `DRY=1` prints the `sbatch`
commands without submitting, `ONLY=EN-IT,ZH-EN_twin` restricts it to some datasets. Outputs: the files of every
fold in `logs/out/final_5fold/<dataset>/fold<N>/`, job logs in `logs/out/benchmark_jobs/`, errors in `logs/err/`.

One fold of one dataset:
```bash
sbatch --export=ALL,DATASET=<dataset folder>,OUT=logs/out/final_5fold/<folder>,LIVE=1 --array=0 \
    pipeline/run_pipeline.sh
```
Without `LIVE=1` the LLM stage is a dry run that only counts the calls. Every stage is skipped when its output
already exists, so a preempted job resumes by resubmitting the same command. The header of `run_pipeline.sh`
lists the stages, their outputs and the options.

The report of one dataset over its five folds:
```bash
STEPS=report FOLDS=1,2,3,4,5 DATASET=<dataset folder> OUT=logs/out/final_5fold/<dataset> \
    bash pipeline/run_pipeline.sh
```

## Reproducibility

Every random choice uses a fixed seed (42 in the models, the fold seeds 42 to 46 in the splits), and the dataset
construction produces the same files at every run (thesis Appendix B). Stages 3-7 start from the saved outputs of
Stages 1-2, the same files the thesis used; a retraining of Stages 1-2 would not give bit-identical embeddings
(some CUDA kernels sum in a non-deterministic order).

## Licence

The code is released under the MIT licence (`LICENSE`). The datasets are derived from DBpedia and distributed in
the release `datasets` under CC BY-SA 3.0, one of the two licences of DBpedia (the other is the GNU Free
Documentation License). The embeddings in the release `embeddings` are computed from these datasets and are
distributed under the same licence, CC BY-SA 3.0.
