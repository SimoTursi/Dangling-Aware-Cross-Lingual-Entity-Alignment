#!/bin/bash
# Builds the nine datasets of the thesis from the DBpedia 2016-10 dumps, with the scripts of fetch/own_datasets/
# and fetch/zh_en_twin/ (thesis Chapter 4 and Appendix A). Not needed to run the pipeline: the same datasets
# are in the GitHub release `datasets` (python3 fetch/download_data.py datasets).
#
# Own datasets (KG1 = EN): steps 1-3 once per language, then steps 4-7 once per dataset, with
# 15,000 matchable pairs and the dangling share of each side (EN, other side):
#   EN-IT sym30  0.30 0.30        EN-FR sym10  0.10 0.10      EN-FR dbp2match  0.5548 0.4400
#   EN-FR sym30  0.30 0.30        EN-FR sym50  0.50 0.50      EN-JA dbp2match  0.7145 0.6057
#   EN-JA sym30  0.30 0.30        EN-FR sym70  0.70 0.70
# (dbp2match: the dangling shares of the official DBP2.0 FR-EN and JA-EN.)
# ZH-EN twin (KG1 = ZH): twin steps 1-7, with their defaults.
#
# The dumps are downloaded into fetch/cache/ on first use; intermediate files go to data/raw/, the datasets to
# data/datasets/. Every run produces the same files (thesis Appendix B). Run from the repository root, on a
# CPU node with at least 16 GB of memory (the twin needs more, about 128 GB was used); it takes hours:
#   bash fetch/build_datasets.sh            # the nine datasets
#   ONLY=own bash fetch/build_datasets.sh   # the eight own datasets only
#   ONLY=twin bash fetch/build_datasets.sh  # the twin only

set -euo pipefail
ROOT=$(pwd)
[[ -f "$ROOT/fetch/build_datasets.sh" ]] || { echo "Run from the repository root" >&2; exit 1; }
PY=${PY:-$ROOT/venv/bin/python3}
ONLY=${ONLY:-all}

variant() {   # variant <lang> <tag> <EN share> <other-side share>: steps 4-7 of one own dataset
    local lang=$1 tag=$2 en=$3 xx=$4
    echo "=== EN-${lang^^} $tag: steps 4-7"
    $PY step4_peel_dense_pool.py --lang=$lang --target-matchable=15000 \
        --en-unaligned-ratio=$en --it-unaligned-ratio=$xx --tag=$tag
    $PY step5_delete_partners.py --lang=$lang --target-matchable=15000 \
        --en-unaligned-ratio=$en --it-unaligned-ratio=$xx --dense-pool-file=dbp2_dense_pool_$tag.tsv --tag=$tag
    $PY step6_fetch_attributes.py $tag --lang=$lang
    $PY step7_build_dataset.py $tag --lang=$lang
}

language() {  # language <lang> <tag:EN share:other-side share> ...: steps 1-3, then every variant
    local lang=$1; shift
    echo "=== EN-${lang^^}: steps 1-3"
    $PY step1_fetch_alignment_pool.py --lang=$lang
    $PY step2_build_closed_graph.py --lang=$lang
    $PY step3_drop_isolated_pairs.py --lang=$lang
    for spec in "$@"; do
        IFS=: read -r tag en xx <<< "$spec"
        variant "$lang" "$tag" "$en" "$xx"
    done
}

if [[ "$ONLY" == all || "$ONLY" == own ]]; then
    cd "$ROOT/fetch/own_datasets"
    language it 15000_sym30:0.30:0.30
    language fr 15000_sym30:0.30:0.30 15000_sym10:0.10:0.10 15000_sym50:0.50:0.50 15000_sym70:0.70:0.70 \
                15000_dbp2match:0.5548:0.4400
    language ja 15000_sym30:0.30:0.30 15000_dbp2match:0.7145:0.6057
fi

if [[ "$ONLY" == all || "$ONLY" == twin ]]; then
    cd "$ROOT/fetch/zh_en_twin"
    for step in step1_fetch_alignment_pool step2_build_closed_graph step3_drop_isolated_pairs \
                step4_select_matchable step5_select_dangling step6_fetch_attributes step7_build_dataset; do
        echo "=== ZH-EN twin: $step"
        $PY $step.py
    done
fi

echo "done: data/datasets/"
