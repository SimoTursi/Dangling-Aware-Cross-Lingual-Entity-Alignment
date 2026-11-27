#!/bin/bash
# Stages 3-7 of the pipeline of the thesis on its nine datasets: for each, one GPU array of 5 folds of
# pipeline/run_pipeline.sh, writing to logs/out/final_5fold/<folder>, the folders that
# pipeline/stage7_summary.py reads. Thesis: Section 6.5, Chapter 7.
#
# The datasets must be in data/datasets/ (python3 fetch/download_data.py datasets), and the embeddings of
# Stages 1-2 in logs/out/final_5fold/<folder>/fold<N>/ (README, section "Stages 1-2").
#
# Plain bash on the login node, from the repository root: it only calls sbatch.
#   bash slurm/launch_pipeline.sh                          # all nine
#   ONLY="EN-IT,ZH-EN_twin" bash slurm/launch_pipeline.sh  # some of them, by folder name
#   DRY=1 bash slurm/launch_pipeline.sh                    # prints the sbatch commands, submits nothing

set -euo pipefail
ROOT=${ROOT:-$(pwd)}
[[ -f "$ROOT/pipeline/run_pipeline.sh" ]] || { echo "Run from the repository root" >&2; exit 1; }
mkdir -p "$ROOT/logs/out/benchmark_jobs" "$ROOT/logs/err"
RUN=$ROOT/pipeline/run_pipeline.sh
DRY=${DRY:-0}
ONLY=${ONLY:-}

# folder (logs/out/final_5fold/<folder>) : dataset folder (data/datasets/<dataset>)
# (sym30 folders have no suffix; the tables label them EN-XX_sym30)
OWN=(
  "EN-IT:general_EN_IT_dbp2_dangling_15000_sym30_openea_dataset"
  "EN-FR:general_EN_FR_dbp2_dangling_15000_sym30_openea_dataset"
  "EN-JA:general_EN_JA_dbp2_dangling_15000_sym30_openea_dataset"
  "EN-FR_dbp2:general_EN_FR_dbp2_dangling_15000_dbp2match_openea_dataset"
  "EN-JA_dbp2:general_EN_JA_dbp2_dangling_15000_dbp2match_openea_dataset"
  "EN-FR_sym10:general_EN_FR_dbp2_dangling_15000_sym10_openea_dataset"
  "EN-FR_sym50:general_EN_FR_dbp2_dangling_15000_sym50_openea_dataset"
  "EN-FR_sym70:general_EN_FR_dbp2_dangling_15000_sym70_openea_dataset"
)

submit() {   # submit <sbatch arguments...>: prints the job id (a fake one in a dry run)
    if [[ "$DRY" == 1 ]]; then echo "DRY: sbatch $*" >&2; echo "DRYJOB"; else sbatch --parsable "$@"; fi
}
want() { [[ -z "$ONLY" || ",$ONLY," == *",$1,"* ]]; }
need_dataset() {
    [[ -d "$ROOT/data/datasets/$1" ]] || {
        echo "data/datasets/$1 is missing: python3 fetch/download_data.py datasets" >&2; exit 1; }
}

for entry in "${OWN[@]}"; do
    FOLDER=${entry%%:*}; DATASET=${entry#*:}
    want "$FOLDER" || continue
    need_dataset "$DATASET"
    PID=$(submit --job-name=pipe_$FOLDER --mem=64G --time=10:00:00 \
                 --export=ALL,DATASET=$DATASET,OUT=$ROOT/logs/out/final_5fold/$FOLDER,LIVE=1 "$RUN")
    echo "$FOLDER: pipeline array $PID   ($DATASET)"
done

if want ZH-EN_twin; then
    D=dbp2_twin_ZH_EN_openea_dataset
    need_dataset "$D"
    # about 200k entities: more memory and time than the own datasets
    PID=$(submit --job-name=pipe_ZH-EN_twin --mem=128G --time=24:00:00 \
                 --export=ALL,DATASET=$D,OUT=$ROOT/logs/out/final_5fold/ZH-EN_twin,LIVE=1 "$RUN")
    echo "ZH-EN_twin: pipeline array $PID   ($D)"
fi
