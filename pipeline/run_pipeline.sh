#!/bin/bash
#SBATCH --job-name=pipeline
#SBATCH --partition=gpu-l40s-preempt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=5:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/out/benchmark_jobs/%x_%A_%a.out
#SBATCH --error=logs/err/%x_%A_%a.err

# Stages 3-7 of the pipeline of the thesis (Chapter 5) on one fold of one dataset (Slurm array task N -> fold N+1,
# or FOLD=N by hand). Thesis: Section 5.1 (the seven stages), Section 6.5 (implementation and hardware).
#
# Stages 1-2 (ContrastEA and SE-GNN) are not in this repository: their embeddings, ce_fold$F.npz and
# segnn_fold$F.npz, must already be in the output folder of the fold (README, section "Stages 1-2").
#
#   fuse    Stage 3, stage3_fusion.py: ranking and detector chosen on validation, top-$TOPK shortlist
#           of every test and valid-half-2 query                                -> queries_*.npz
#   router  Stage 4, stage4_router.py, router score and thresholds              -> router_fold$F*.npz
#   llm     Stages 5-6, stage5_6_llm.py on a local Rizzo Flow server: DRY RUN unless LIVE=1; with LIVE=1
#           makes the calls, then prints the alignment F1 before the LLM, after it and after one-to-one
#   report  Stage 7, stage7_report.py over $FOLDS (run it once all folds are done, on a login node)
#
# Every stage is skipped when its output already exists (FORCE=1 redoes it), so a preempted or failed job is
# resumed by resubmitting the same command. Submit from the repository root.
#
# Usage:
#   sbatch --export=ALL,DATASET=<name>,LIVE=1 pipeline/run_pipeline.sh       # all 5 folds
#   sbatch --export=ALL,DATASET=<name> --array=0 pipeline/run_pipeline.sh    # fold 1, LLM dry run
#   STEPS=report FOLDS=1,2,3,4,5 DATASET=<name> bash pipeline/run_pipeline.sh
# slurm/launch_pipeline.sh submits the nine datasets of the thesis.
#
# Environment: PY (default venv/bin/python3), RIZZO_DIR (default ~/rizzo-flow), RIZZO_LLAMA_DIR
# (default $RIZZO_DIR/runtimes/llama-161755f-cuda128, built by slurm/rizzo_build_llamacpp.sbatch).

set -euo pipefail

ROOT=${ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}
[[ -f "$ROOT/pipeline/run_pipeline.sh" ]] || { echo "Run or submit from the repository root (ROOT=$ROOT)" >&2; exit 1; }
PY=${PY:-$ROOT/venv/bin/python3}
DATASET=${DATASET:-general_EN_IT_dbp2_dangling_15000_sym30_openea_dataset}
FOLD=${FOLD:-$(( ${SLURM_ARRAY_TASK_ID:-0} + 1 ))}
FOLDS=${FOLDS:-1,2,3,4,5}
STEPS=${STEPS:-"fuse router llm"}
TOPK=25              # shortlist: top-25 plus NONE, the 26 options of Rizzo Flow (thesis 5.5.2)
COVERAGE=0.9         # router threshold at 90% coverage (thesis 5.4.4)
LIVE=${LIVE:-0}
FORCE=${FORCE:-0}
PS=_poolfull         # file-name suffix of the full candidate pool (thesis 6.2)
OUT_ROOT=${OUT:-$ROOT/logs/out/pipeline/$DATASET}   # override for a second run of the same dataset
OUT=$OUT_ROOT/fold$FOLD    # every fold gets its own subfolder: <OUT_ROOT>/fold1 ... fold5
mkdir -p "$OUT"

CE=$OUT/ce_fold$FOLD.npz      # Stage 1 output, ContrastEA embeddings (not produced here)
SG=$OUT/segnn_fold$FOLD.npz   # Stage 2 output, SE-GNN embeddings (not produced here)
QT=$OUT/queries_fold${FOLD}_top$TOPK$PS.npz
QV=$OUT/queries_valid_fold${FOLD}_top$TOPK$PS.npz
RT=$OUT/router_fold$FOLD$PS.npz
ANS=$OUT/llm_answers_fold${FOLD}_v3_top${TOPK}_valid_rizzo$PS.npz   # prompt v3, cutoff from validation, Rizzo Flow
# ------------------------------------------------------------- messages ----
# Every stage prints a banner (what it does, what it reads, what it writes, where to
# look in its own output) and, when it ends, the time it took. A failure names the
# stage it happened in.
RUN_T0=$(date +%s)
CURRENT_STAGE=""
STAGE_T0=$RUN_T0

rule() { printf '%*s\n' 88 '' | tr ' ' '='; }
fmt_secs() { printf '%dm%02ds' $(( $1 / 60 )) $(( $1 % 60 )); }

stage_start() {   # stage_start <key> <stage number> <title> <what> <reads> <writes> <in this log>
    CURRENT_STAGE=$1
    STAGE_T0=$(date +%s)
    rule
    echo "[STAGE $2: $1] $3"
    echo "  what      : $4"
    echo "  reads     : $5"
    echo "  writes    : $6"
    echo "  in the log: $7"
    echo "  started   : $(date '+%F %T')   (dataset $DATASET, fold $FOLD)"
    rule
}

stage_end() {     # stage_end <key>
    local now=$(date +%s)
    echo
    echo "[STAGE $1 DONE] took $(fmt_secs $(( now - STAGE_T0 )))   (epoch $STAGE_T0-$now)"
    echo
    CURRENT_STAGE=""
}

trap 'rc=$?; echo >&2; echo "[FAILED] stage \"${CURRENT_STAGE:-setup}\" stopped the run (exit code $rc). Dataset $DATASET, fold $FOLD. Stages already done are kept; rerun the same command to resume." >&2' ERR

need() {  # need <step> <output>: true when the step has to run
    [[ " $STEPS " == *" $1 "* ]] || return 1
    if [[ -e "$2" && "$FORCE" != 1 ]]; then
        echo "[STAGE $1 SKIPPED] output already exists: $2   (FORCE=1 to redo it)"
        echo
        return 1
    fi
}

# background processes (the LLM server), stopped when the run ends however it ends
BG_PIDS=""
trap 'kill $BG_PIDS 2>/dev/null || true' EXIT
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
rule
echo "PIPELINE RUN  $(date '+%F %T')"
echo "  pair / dataset : $DATASET"
echo "  fold           : $FOLD   (folds are independent 30/20/50 partitions of the whole dataset)"
echo "  stages to run  : $STEPS   (FORCE=$FORCE: 1 redoes stages whose output exists)"
echo "  configuration  : shortlist top-$TOPK, router coverage $COVERAGE, LLM Rizzo Flow, LIVE=$LIVE"
echo "  output folder  : $OUT"
echo "  machine        : $(hostname), GPU: ${GPU_NAME:-none}, Slurm job ${SLURM_JOB_ID:-none}"
echo
echo "  Stage order : 3 fuse -> 4 router -> 5-6 llm   (+ 7 report, on request)"
echo "  Each stage writes a file the next one reads; a stage whose file exists is skipped."
rule
echo

if need fuse "$QT"; then
    for f in "$CE" "$SG"; do
        [[ -e "$f" ]] || { echo "Missing $f: the embeddings of Stages 1-2 are not produced by this repository (README, section \"Stages 1-2\")" >&2; exit 1; }
    done
    stage_start fuse 3 "Fusion and detector: combine the two models" \
        "learns, per query, how much to trust ContrastEA against SE-GNN (4 ranking mechanisms) and which detector to use (4 variants); the pair (ranking, detector) is chosen on validation half 2, never on test; then writes the top-$TOPK candidates of every query" \
        "$CE and $SG" \
        "$QT (test queries) and $QV (validation half 2, used to fit the router)" \
        "validation results of every mechanism and detector, the line '-> selected on validation: mechanism=..., detector=...', 'best single model' against the fusion (F1 BEFORE the LLM), residual = matchable queries still wrongly rejected"
    $PY "$ROOT/pipeline/stage3_fusion.py" --dataset="$DATASET" --fold="$FOLD" \
        --model1="$CE" --model2="$SG" --topk="$TOPK" \
        --save-queries="$QT" --save-queries-valid="$QV"
    stage_end fuse
fi

if need router "$RT"; then
    stage_start router 4 "Router: which queries deserve an LLM call" \
        "fits a regularised logistic regression per side (accepted and rejected queries) on validation half 2 that predicts 'the current answer is wrong', and scores every test query; the LLM is called on those at or above the threshold of their side" \
        "$QT and $QV" \
        "$RT (one score per test query)" \
        "per side: the threshold set on validation and how many test queries reach it"
    $PY "$ROOT/pipeline/stage4_router.py" --queries="$QT" --valid="$QV" --coverage="$COVERAGE"
    stage_end router
fi

if [[ " $STEPS " == *" llm "* ]]; then
    stage_start llm 5-6 "LLM: decide the uncertain queries" \
        "for the queries the router selected, shows Rizzo Flow the query profile and its top-$TOPK candidates (prompt v3) and takes its choice or NONE as the answer; then applies the one-to-one constraint (a candidate can be chosen by one query only)" \
        "$QT and $RT; the entity profiles (names, attributes, relations) of the dataset" \
        "$ANS (one answer per selected query)" \
        "number of calls, then F1: 'Baseline' = fusion without LLM, 'Every LLM answer taken as-is', 'After the one-to-one constraint' = FINAL F1 of the pipeline"
    ARGS=(--dataset="$DATASET" --queries="$QT" --router="$RT")
    if [[ "$LIVE" == 1 ]]; then
        # Local server on this GPU node, started for this stage only (thesis 5.5.2).
        # One port per Slurm task: two tasks (e.g. fold 1 of two pairs) can land on the same
        # node, and a shared port would let one task's server serve, then kill, the other's.
        PORT=$(( 20000 + ${SLURM_JOB_ID:-$FOLD} % 20000 ))
        export PATH="$HOME/.local/bin:$PATH"
        set +eu   # the module system's own scripts are not safe under -e / -u
        module purge; module load GCCcore/13.3.0 CUDA/12.8.0   # Spartan modules; adapt to the cluster
        set -eu
        RIZZO_DIR=${RIZZO_DIR:-$HOME/rizzo-flow}
        export RIZZO_LLAMA_DIR=${RIZZO_LLAMA_DIR:-$RIZZO_DIR/runtimes/llama-161755f-cuda128}
        (cd "$RIZZO_DIR" && uv run rizzo serve --device cuda --port $PORT --ctx 32768 \
            > "$OUT/rizzo_serve_fold$FOLD.log" 2>&1) &
        SERVER_PID=$!
        BG_PIDS="$BG_PIDS $SERVER_PID"
        echo "[llm] starting the local Rizzo Flow server on port $PORT (its log: $OUT/rizzo_serve_fold$FOLD.log)"
        SERVER_UP=0
        for i in $(seq 1 90); do
            if curl -s http://127.0.0.1:$PORT/v1/models > /dev/null; then SERVER_UP=1; break; fi
            sleep 2
        done
        if [[ "$SERVER_UP" == 1 ]]; then
            echo "[llm] Rizzo Flow server ready after about $(( i * 2 )) s"
        else
            echo "[llm] WARNING: the Rizzo Flow server did not answer within 180 s; the calls below will fail or retry. See $OUT/rizzo_serve_fold$FOLD.log" >&2
        fi
        ARGS+=(--base-url=http://127.0.0.1:$PORT)
        echo "[llm] LIVE: making the calls, answers -> $ANS"
        T=$(date +%s)
        $PY "$ROOT/pipeline/stage5_6_llm.py" "${ARGS[@]}" --live --save-answers="$ANS"
        echo "[time] llm calls: $(( $(date +%s) - T ))s"
        echo
        echo "[llm] calls done; now the Table-4 F1 of this fold (read from the saved answers, no further calls)"
        T=$(date +%s)
        $PY "$ROOT/pipeline/stage5_6_llm.py" --queries="$QT" --answers="$ANS"
        echo "[time] llm F1 report: $(( $(date +%s) - T ))s"
    else
        echo "[llm] DRY RUN: only counts how many calls would be made, no LLM is called (LIVE=1 to make them)"
        $PY "$ROOT/pipeline/stage5_6_llm.py" "${ARGS[@]}"
    fi
    stage_end llm
fi

if [[ " $STEPS " == *" report "* ]]; then
    stage_start report 7 "Report: the result over the folds" \
        "reads the saved queries and LLM answers of folds $FOLDS and recomputes every number with the pipeline's own functions" \
        "$OUT_ROOT/fold<N>/queries_*.npz and llm_answers_*.npz" \
        "nothing (printed only)" \
        "per-fold table, mean +- std over the folds, the ranking+detector chosen per fold"
    $PY "$ROOT/pipeline/stage7_report.py" --folds="$FOLDS" \
        --queries="$OUT_ROOT/fold{F}/queries_fold{F}_top$TOPK$PS.npz" \
        --answers="$OUT_ROOT/fold{F}/llm_answers_fold{F}_v3_top${TOPK}_valid_rizzo$PS.npz"
    stage_end report
fi

rule
echo "RUN FINISHED  $(date '+%F %T')   total $(fmt_secs $(( $(date +%s) - RUN_T0 )))   (dataset $DATASET, fold $FOLD)"
echo "  files of this fold in $OUT:"
ls -lh "$OUT" | awk 'NR>1 {printf "    %8s  %s\n", $5, $9}'
echo "  all datasets, one table: venv/bin/python3 pipeline/stage7_summary.py"
rule
