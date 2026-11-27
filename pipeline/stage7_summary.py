"""
The result of the pipeline on every dataset, one table: the pipeline rows of thesis Section 7.1 (alignment F1,
reject F1, Hits@1) and the stages of Section 7.2 (fusion, LLM as-is, final, oracle).

Reads the files of the 5-fold runs written by slurm/launch_pipeline.sh
(<root>/<folder>/fold<F>/queries_fold<F>_top25_poolfull.npz and the matching llm_answers file) and prints, with
stage7_report.fold_report:
  1. one row per dataset, mean +- std over the folds: fusion F1, LLM as-is F1, final F1, final P / R, reject F1,
     Hits@1, calls per fold, oracle F1;
  2. the final F1 of every fold;
  3. the ranking mechanism and detector that stage3_fusion.py selected on validation for every fold.
Read-only, no LLM calls. A fold missing a file is reported and skipped, so the table can be printed while some
folds are still running.

Usage (from the repository root):
    python3 pipeline/stage7_summary.py [--root=logs/out/final_5fold] [--pairs=EN-IT,EN-FR,...]
        [--folds=1,2,3,4,5]
--pairs defaults to every sub-folder of --root.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage7_report import ROOT, fold_report, folder_of_label, label_of_folder, print_table, sort_labels, mean_std as _mean_std

DECIMALS = 3
# the file names written by run_pipeline.sh: top-25 shortlist, prompt v3, cutoff from validation, Rizzo Flow,
# full candidate pool
QUERIES = "queries_fold{F}_top25_poolfull.npz"
ANSWERS = "llm_answers_fold{F}_v3_top25_valid_rizzo_poolfull.npz"


def mean_std(values, decimals=DECIMALS):
    return _mean_std(values, decimals)


if __name__ == "__main__":
    flags = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    root = Path(flags.get("root", "logs/out/final_5fold"))
    root = root if root.is_absolute() else ROOT / root
    # --pairs accepts both the label (EN-IT_sym30) and the folder name (EN-IT)
    pairs = ([label_of_folder(p) for p in flags["pairs"].split(",")] if "pairs" in flags
             else sort_labels(label_of_folder(p.name) for p in root.iterdir() if p.is_dir()))
    folds = [int(f) for f in flags.get("folds", "1,2,3,4,5").split(",")]

    results, missing = {}, []
    for pair in pairs:
        rows = []
        for f in folds:
            d = root / folder_of_label(pair) / f"fold{f}"
            q, a = d / QUERIES.format(F=f), d / ANSWERS.format(F=f)
            if q.exists() and a.exists():
                rows.append(fold_report(f, q, a))
            else:
                missing.append(f"{pair} fold {f}")
        results[pair] = rows

    print(f"Root: {root}\n")

    summary = []
    for pair, rows in results.items():
        if not rows:
            summary.append([pair, 0, "(no complete fold)"] + [""] * 8)
            continue
        summary.append([pair, len(rows)]
                       + [mean_std([r[k][m] for r in rows]) for k, m in
                          (("baseline", "f1"), ("as_is", "f1"), ("final", "f1"),
                           ("final", "precision"), ("final", "recall"))]
                       + [mean_std([r["rej_final"] for r in rows]), mean_std([r["hits1_final"] for r in rows], 2),
                          f"{np.mean([r['calls'] for r in rows]):.0f}", mean_std([r["oracle"]["f1"] for r in rows])])
    print_table("MEAN +- STD OVER THE FOLDS PRESENT",
                ["dataset", "folds", "fusion F1", "LLM as-is F1", "final F1", "final P", "final R",
                 "reject F1", "Hits@1 (%)", "calls/fold", "oracle F1"], summary, left=1)

    per_fold = []
    for pair, rows in results.items():
        by_fold = {r["fold"]: r["final"]["f1"] for r in rows}
        per_fold.append([pair] + [f"{by_fold[f]:.{DECIMALS}f}" if f in by_fold else "-" for f in folds])
    print_table("FINAL F1 PER FOLD ('-' = missing or failed)",
                ["dataset"] + [f"fold {f}" for f in folds], per_fold, left=1)

    selected = []
    for pair, rows in results.items():
        for i, r in enumerate(rows):
            selected.append([pair if i == 0 else "", f"fold {r['fold']}", r["combo"]])
        selected.append(None)
    if selected:
        selected.pop()
    print_table("SELECTED ON VALIDATION PER FOLD (ranking mechanism + detector)",
                ["dataset", "fold", "selection"], selected, left=3)

    if missing:
        print("Not found (still running, or failed): " + ", ".join(missing))
