"""
Report over the folds: Stage 7 of the pipeline (run_pipeline.sh, STEPS=report). Thesis: Section 6.3 (metrics),
Section 7.1 and 7.2 (the numbers it prints).

Reads, per fold, the test query file of stage3_fusion.py and the answers file of stage5_6_llm.py, and computes with
the pipeline's own functions (`check_alignment`, `apply_answers`, `enforce_one_to_one`, `table4`):
  fusion     the alignment F1 of Stage 3, before the LLM
  LLM as-is  every LLM answer applied, before one-to-one
  final      after one-to-one: the result of the pipeline (P, R, F1)
  reject F1  of the final accept/reject decision (dangling = positive class)
  Hits@1     of the top-1 after the LLM answers, before one-to-one (matchable queries, full pool)
  oracle     perfect answers on exactly the queries the router called: a called matchable query whose gold is in
             the shortlist becomes correct, every other called query is rejected; uncalled queries keep Stage 3
then the mean +- std over the folds. Read-only, no LLM calls. stage7_summary.py uses `fold_report` for the
table over the nine datasets.

Usage:
    python3 stage7_report.py --folds=1,2,3,4,5 --queries=<path with {F}> --answers=<path with {F}>
`{F}` is replaced by the fold number; paths are relative to the repository root unless absolute.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage5_6_llm import alignment_precision_recall_f1, apply_answers, check_alignment, enforce_one_to_one, table4

ROOT = Path(__file__).resolve().parent.parent


def resolve(template, fold):
    p = Path(template.replace("{F}", str(fold)))
    return p if p.is_absolute() else ROOT / p


def reject_f1(accepted, n_m):
    """F1 of the reject decision, dangling = positive class (queries from n_m on are dangling)."""
    dang = np.arange(len(accepted)) >= n_m
    tp, pred, pos = int((dang & ~accepted).sum()), int((~accepted).sum()), int(dang.sum())
    p, r = (tp / pred if pred else 0.0), (tp / pos if pos else 0.0)
    return 2 * p * r / (p + r) if p + r else 0.0


def fold_report(fold, q_path, a_path):
    q = dict(np.load(q_path, allow_pickle=False))
    ans = np.load(a_path)
    alignment = check_alignment(q, ans, f"fold {fold}")
    n_m = int(q["n_matchable"])
    n_q = len(q["accepted"])
    called = ans["choice"] != -2

    baseline = alignment_precision_recall_f1(int(q["n_correct"]), int(q["n_accepted_total"]), n_m)
    acc, top1, cor = apply_answers(q, ans["choice"])
    as_is = table4(acc, cor, n_m)
    acc_f, _, cor_f = enforce_one_to_one(q, acc, top1)
    final = table4(acc_f, cor_f, n_m)

    rej_baseline, rej_final = reject_f1(q["accepted"].astype(bool), n_m), reject_f1(acc_f.astype(bool), n_m)
    # Hits@1 (%): matchable queries whose top-1 is the gold, the top-1 being the fusion's (hits1) or, after the
    # LLM, its pick where it overrode the fusion (hits1_final); accept/reject plays no role
    hits1 = 100.0 * float((q["top1_uri"][:n_m] == q["gold_uri"][:n_m]).mean())
    hits1_final = 100.0 * float((top1[:n_m] == q["gold_uri"][:n_m]).mean())

    matchable = np.arange(n_q) < n_m
    reachable = np.array([q["gold_uri"][i] in q["shortlist_uri"][i] for i in range(n_q)])
    acc_o, cor_o = q["accepted"].copy(), q["correct"].copy()
    fix = called & matchable & reachable
    acc_o[called] = False
    cor_o[called] = False
    acc_o[fix] = True
    cor_o[fix] = True
    oracle = table4(acc_o, cor_o, n_m)

    latency = ans["latency_s"][called & ~np.isnan(ans["latency_s"])]
    # ranking mechanism + detector selected by stage3_fusion.py on validation (stored in the query file)
    combo = f"{q['mechanism']} + {q['detector']}"
    return dict(fold=fold, combo=combo, calls=int(called.sum()), n_q=n_q, baseline=baseline, as_is=as_is,
                final=final, oracle=oracle, rej_baseline=rej_baseline, rej_final=rej_final, hits1=hits1,
                hits1_final=hits1_final, latency=latency, alignment=alignment,
                width=q["shortlist_uri"].shape[1])


# display order of the datasets in the summary table, by output folder (logs/out/final_5fold/<folder>); the sym30
# folders are EN-IT, EN-FR, EN-JA and are labelled EN-XX_sym30
LABEL_ORDER = ("EN-IT_sym30", "EN-FR_sym30", "EN-JA_sym30", "EN-FR_dbp2", "EN-JA_dbp2",
               "EN-FR_sym10", "EN-FR_sym50", "EN-FR_sym70", "ZH-EN_twin")


def sort_labels(labels):
    return sorted(labels, key=lambda l: (LABEL_ORDER.index(l) if l in LABEL_ORDER else len(LABEL_ORDER), l))


def label_of_folder(folder):
    return folder + "_sym30" if folder in ("EN-IT", "EN-FR", "EN-JA") else folder


def folder_of_label(label):
    return label[:-len("_sym30")] if label.endswith("_sym30") else label


def mean_std(values, decimals=4):
    v = np.asarray(values, dtype=float)
    return (f"{v.mean():.{decimals}f} +- {v.std(ddof=1):.{decimals}f}" if len(v) > 1
            else f"{v.mean():.{decimals}f}")


def print_table(title, header, rows, left=2):
    """Prints rows (lists of cells; None = group separator) with every column sized to its content. The first
    `left` columns are left-aligned, the others right-aligned."""
    widths = [max(len(str(r[i])) for r in [header] + [r for r in rows if r]) for i in range(len(header))]

    def fmt(r):
        return "  ".join(str(c).ljust(w) if i < left else str(c).rjust(w)
                         for i, (c, w) in enumerate(zip(r, widths)))
    rule = "-" * len(fmt(header))
    print(title)
    print(rule)
    print(fmt(header))
    print(rule)
    for r in rows:
        print(rule if r is None else fmt(r))
    print(rule)
    print()


if __name__ == "__main__":
    flags = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    if "queries" not in flags or "answers" not in flags:
        raise SystemExit(__doc__)
    folds = [int(f) for f in flags.get("folds", "1,2,3,4,5").split(",")]
    rows = [fold_report(f, resolve(flags["queries"], f), resolve(flags["answers"], f)) for f in folds]

    print("Alignment:")
    for r in rows:
        print(f"  {r['alignment']}")

    print(f"\nPer fold (top-{rows[0]['width']} shortlist, final = LLM + one-to-one):")
    print(f"  {'fold':>4} {'calls':>6} {'fusion F1':>9} {'LLM F1':>8} {'final P':>8} {'final R':>8} "
          f"{'final F1':>9} {'rej F1':>7} {'Hits@1':>7} {'oracle':>8} {'lat med s':>10}")
    for r in rows:
        lat = f"{np.median(r['latency']):>10.3f}" if len(r["latency"]) else f"{'n/a':>10}"
        print(f"  {r['fold']:>4} {r['calls']:>6} {r['baseline']['f1']:>9.4f} {r['as_is']['f1']:>8.4f} "
              f"{r['final']['precision']:>8.4f} {r['final']['recall']:>8.4f} {r['final']['f1']:>9.4f} "
              f"{r['rej_final']:>7.4f} {r['hits1_final']:>7.2f} {r['oracle']['f1']:>8.4f} {lat}")

    print("\nSelected on validation, per fold (ranking mechanism + detector):")
    for r in rows:
        print(f"  fold {r['fold']}: {r['combo']}")

    print("\nMean +- std (sample std over folds):")
    print(f"  fusion F1     {mean_std([r['baseline']['f1'] for r in rows])}")
    print(f"  LLM as-is F1  {mean_std([r['as_is']['f1'] for r in rows])}")
    print(f"  final F1      {mean_std([r['final']['f1'] for r in rows])}")
    print(f"  final P       {mean_std([r['final']['precision'] for r in rows])}")
    print(f"  final R       {mean_std([r['final']['recall'] for r in rows])}")
    print(f"  reject F1     {mean_std([r['rej_final'] for r in rows])}")
    print(f"  Hits@1 (%)    {mean_std([r['hits1_final'] for r in rows], 2)}")
    print(f"  oracle F1     {mean_std([r['oracle']['f1'] for r in rows])}")
    print(f"\nCalls: {np.mean([r['calls'] for r in rows]):.0f} per fold on average "
          f"(of {rows[0]['n_q']} queries per fold)")
