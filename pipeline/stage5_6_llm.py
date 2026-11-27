"""
LLM stage and one-to-one constraint: Stages 5 and 6 of the pipeline (run by pipeline/run_pipeline.sh).
Thesis: Section 5.5 (the LLM), Section 5.6 (one-to-one), Appendix C (the prompt).

The LLM is Rizzo Flow, a local server with a typed "System One" interface (POST <base-url>/v1/systemone). For each
called query it receives a `state` (the query entity's profile; entity_profile below) and one `choice`
question whose options are the profiles of the query's top-25 candidates from the query file of stage3_fusion.py
plus NONE. The answer is one of the options (and a confidence, saved but not used).

CALL SELECTION (5.4.4): every query whose router score (stage4_router.py) reaches the threshold of its side.

ANSWERS (5.5.2, "What the answer does"): every answer is applied as it is. On a rejected query a candidate
accepts it with that candidate; on an accepted query NONE rejects it and another candidate becomes the top-1. A
failed call leaves the decision of Stage 3. Then the one-to-one constraint (5.6) keeps, for every target claimed
by more than one query, the claimant with the highest fused similarity: the result is the final F1 of the
pipeline.

Calling and scoring are two separate runs:
  --live --save-answers=<file>   makes the calls and saves the answer of every query, every 20 calls; an
                                 interrupted run resumes from the file, failed calls are retried by rerunning
  --answers=<file>               reads the saved answers and prints the alignment F1 before the LLM, after it,
                                 and after one-to-one; no calls
Without --live and --answers it is a dry run: it prints how many calls would be made.

Usage (run_pipeline.sh passes these):
    python3 stage5_6_llm.py --dataset=<name> --queries=<test.npz> --router=<router.npz> \
        --base-url=http://127.0.0.1:<port> --live --save-answers=<answers.npz>
    python3 stage5_6_llm.py --queries=<test.npz> --answers=<answers.npz>
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage3_fusion import alignment_precision_recall_f1


# ------------------------------------------------------------------------------------ entity profiles ----
# Thesis: Section 5.5.2, paragraph "The candidates and their profiles". A DBpedia URI becomes a short text block
# read from the dataset's own attr_triples_{1,2} and rel_triples_{1,2}: the entity's name, up to 8 attributes and
# up to 6 relations, the first ones in file order, with predicates and objects turned into readable names. This
# is what the LLM sees of the query and of each candidate.


def load_triples(path: Path):
    """URI -> list[(predicate, object)], in file order (in attr_triples the object is a literal, in rel_triples
    another URI)."""
    triples = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3:
                continue
            s, p, o = parts
            triples[s].append((p, o))
    return triples


def local_name(uri: str) -> str:
    """Last path segment or fragment of a URI, with underscores as spaces: 'name' from
    http://dbpedia.org/property/name, 'Amsterdam' from .../resource/Amsterdam."""
    frag = uri.rsplit("#", 1)[-1].rsplit("/", 1)[-1]
    return frag.replace("_", " ")


def entity_profile(uri: str, attrs: dict, rels: dict, max_attrs=8, max_rels=6) -> str:
    """The profile of one entity:

        Entity: <name>
        Attributes:
          - <predicate>: <literal>        (at most max_attrs, file order)
        Relations:
          - <predicate>: <entity name>    (at most max_rels, file order)

    The caps keep a request of 26 profiles (the query and its 25 candidates) within a reasonable size."""
    lines = [f"Entity: {local_name(uri)}"]
    a = attrs.get(uri, [])
    if a:
        lines.append("Attributes:")
        for p, o in a[:max_attrs]:
            lines.append(f"  - {local_name(p)}: {o}")
    r = rels.get(uri, [])
    if r:
        lines.append("Relations:")
        for p, o in r[:max_rels]:
            lines.append(f"  - {local_name(p)}: {local_name(o)}")
    return "\n".join(lines)


LOCAL_PATH = "/v1/systemone"
MODEL = "rizzo-latest"

# The prompt of the thesis (Appendix C), the same text for every language pair.
INSTRUCTIONS = (
    "Which CANDIDATE entity, if any, refers to the SAME real-world entity as the "
    "QUERY entity in state?\n\n"
    "The query and the candidates come from two different knowledge graphs, possibly in "
    "different languages and writing systems. The same entity can carry a translated name, "
    "a transliterated name, or an entirely different name on each side (a local title, a "
    "common name against a scientific one, an abbreviation). Do not require the names to "
    "look alike: judge by the attributes and relations, such as dates, places, people, "
    "organisations, quantities, types and parent entities.\n\n"
    "Two entities are NOT the same when:\n"
    "  - one is BROADER or NARROWER than the other: a group and one of its members, a "
    "whole and one of its parts, a class and one of its instances, a higher and a lower "
    "level of the same hierarchy;\n"
    "  - they are DIFFERENT ITEMS OF THE SAME KIND that look alike: another work in the "
    "same series, another edition, version or season, another person, place or "
    "organisation with the same name.\n\n"
    "Choose NONE when no candidate is the same entity. NONE is the right answer whenever "
    "the query's counterpart is simply absent from the candidates."
)


def build_state_and_question(query_uri, cand_uris, attrs, rels):
    """`state` is the query's profile; the options (`criteria`) are the shortlist's profiles plus NONE. The keys
    are positional (`candidate_1` = the current top-1, ...), so the answer maps straight back to a rank."""
    state = entity_profile(query_uri, attrs, rels)
    criteria = {f"candidate_{i + 1}": entity_profile(u, attrs, rels) for i, u in enumerate(cand_uris)}
    criteria["NONE"] = "No listed candidate is the same entity as the query."
    return state, {"type": "choice", "instructions": INSTRUCTIONS, "criteria": criteria}


def call_systemone(url, api_key, state, question, timeout=60, retries=4, meta=None):
    """One request, retried on transient failures (5xx, 429, timeouts, connection resets) with exponential
    backoff: `retries=4` means up to 5 attempts. Any other 4xx is raised at once. `meta` receives `attempts` and
    `latency_s`, the wall time of the successful attempt only. `api_key` may be None (a server started without
    RIZZO_API_KEY): no Authorization header is sent then."""
    body = json.dumps({"model": MODEL, "state": state, "questions": {"match": question}}).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    for attempt in range(retries + 1):
        try:
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                out = json.loads(resp.read())
            if meta is not None:
                meta["latency_s"] = time.perf_counter() - t0
                meta["attempts"] = attempt + 1
            return out
        except urllib.error.HTTPError as e:
            if (e.code < 500 and e.code != 429) or attempt == retries:
                raise
            retry_after = e.headers.get("Retry-After") if e.headers else None
            if e.code == 429 and retry_after and retry_after.isdigit():
                time.sleep(int(retry_after))
                continue
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries:
                raise
        time.sleep(2 ** attempt)


def choice_and_confidence(response_json, n_candidates):
    """choice: 0..n_candidates-1 for a candidate, -1 for NONE, -2 if the response holds no usable answer.
    confidence: the response's own, or derived from its probabilities as (n * p_max - 1) / (n - 1)."""
    try:
        answer = response_json["answers"]["match"]
        picked = answer["choice"]
    except (KeyError, TypeError):
        return -2, 0.0
    confidence = answer.get("confidence")
    if confidence is None:
        probs = answer.get("probabilities", {})
        if not probs:
            return -2, 0.0
        p_max = max(probs.values())
        n = len(probs)
        confidence = max(0.0, (n * p_max - 1) / (n - 1)) if n > 1 else 1.0
    if picked == "NONE":
        return -1, float(confidence)
    if isinstance(picked, str) and picked.startswith("candidate_"):
        idx = int(picked.rsplit("_", 1)[1]) - 1
        if 0 <= idx < n_candidates:
            return idx, float(confidence)
    return -2, 0.0


def check_alignment(q, ans, label="--answers"):
    """Row i of an answers file must be the answer for row i of the query file: checked by `query_uri`."""
    n_q = len(q["query_uri"])
    if len(ans["choice"]) != n_q:
        raise SystemExit(f"{label} has {len(ans['choice'])} rows but --queries has {n_q}: "
                         f"mismatched fold/file pair")
    width = q["shortlist_uri"].shape[1]
    if int(ans["choice"].max()) >= width:
        raise SystemExit(f"{label} picks a candidate beyond the top-{width} shortlist of --queries")
    bad = np.where(ans["query_uri"] != q["query_uri"])[0]
    if len(bad):
        raise SystemExit(f"{label}: {len(bad)} rows have a different query_uri than --queries "
                         f"(first at row {bad[0]}): the answers do not belong to this file")
    return f"{label}: all {n_q} rows verified against --queries by query_uri"


def apply_answers(q, choice):
    """The rule of thesis 5.5.2. Returns new (accepted, top1_uri, correct). choice -2 (not called, or no usable
    answer) leaves the query as Stage 3 left it."""
    accepted = q["accepted"].copy()
    top1_uri = q["top1_uri"].copy()
    n_q = len(accepted)
    n_m = int(q["n_matchable"])
    shortlist_uri = q["shortlist_uri"]

    # a rejected query with a candidate as answer is accepted with that candidate
    was_rejected = ~accepted
    override_reject = was_rejected & (choice != -1) & (choice != -2)
    idx = np.where(override_reject)[0]
    accepted[idx] = True
    top1_uri[idx] = shortlist_uri[idx, choice[idx]]

    # an accepted query answered NONE is rejected; answered with another candidate, that candidate is the top-1
    was_accepted = accepted & ~override_reject
    override_accept = was_accepted & (choice != 0) & (choice != -2)
    idx = np.where(override_accept)[0]
    picked_none = choice[idx] == -1
    accepted[idx[picked_none]] = False
    picked_other = idx[~picked_none]
    top1_uri[picked_other] = shortlist_uri[picked_other, choice[picked_other]]

    gold_uri = q["gold_uri"]
    correct = np.zeros(n_q, dtype=bool)
    correct[:n_m] = accepted[:n_m] & (top1_uri[:n_m] == gold_uri[:n_m])
    return accepted, top1_uri, correct


def enforce_one_to_one(q, accepted, top1_uri):
    """Stage 6 (thesis 5.6): a target can be the answer of one query only. For every target claimed by several
    accepted queries, the claimant with the highest fused similarity to it (its value in `shortlist_sim`) keeps
    it, the others are rejected. Returns new (accepted, top1_uri, correct); a rejected claimant keeps its
    `top1_uri`, which is ignored once `accepted` is False."""
    accepted = accepted.copy()
    n_m = int(q["n_matchable"])
    shortlist_uri, shortlist_sim = q["shortlist_uri"], q["shortlist_sim"]

    idx = np.where(accepted)[0]
    strength = np.full(len(accepted), -1.0)
    for i in idx:
        hit = np.where(shortlist_uri[i] == top1_uri[i])[0]
        if len(hit):
            strength[i] = shortlist_sim[i, hit[0]]

    by_target = {}
    for i in idx:
        by_target.setdefault(str(top1_uri[i]), []).append(i)
    for claimants in by_target.values():
        if len(claimants) > 1:
            keep = max(claimants, key=lambda j: strength[j])
            for j in claimants:
                if j != keep:
                    accepted[j] = False

    gold_uri = q["gold_uri"]
    correct = np.zeros(len(accepted), dtype=bool)
    correct[:n_m] = accepted[:n_m] & (top1_uri[:n_m] == gold_uri[:n_m])
    return accepted, top1_uri, correct


def router_call_mask(router):
    """The queries to call (thesis 5.4.4): router score at or above the threshold of the query's side, both
    thresholds set on validation by stage4_router.py."""
    score, side = router["router_score"], router["side"]
    thr = np.where(side == "accepted", float(router["thr_accepted"]), float(router["thr_rejected"]))
    return score >= thr


def table4(accepted, correct, n_m):
    return alignment_precision_recall_f1(int(correct[:n_m].sum()), int(accepted.sum()), n_m)


if __name__ == "__main__":
    flags = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    bool_flags = {a[2:] for a in sys.argv[1:] if a.startswith("--") and "=" not in a}

    if "queries" not in flags:
        raise SystemExit(__doc__)
    q = dict(np.load(flags["queries"], allow_pickle=False))
    n_q = len(q["accepted"])
    n_m = int(q["n_matchable"])
    topk = q["shortlist_uri"].shape[1]
    n_accepted = int(q["accepted"].sum())
    print(f"Query file: {flags['queries']} ({n_q} queries, {n_m} matchable, "
          f"{n_accepted} accepted, {n_q - n_accepted} rejected)")

    # ---- scoring: no calls, the F1 from the saved answers ----
    if "answers" in flags:
        ans = np.load(flags["answers"])
        print(check_alignment(q, ans))
        choice = ans["choice"]
        called = choice != -2
        print(f"Answers: {int(called.sum())}/{n_q} queries called and answered")
        lat = ans["latency_s"][~np.isnan(ans["latency_s"])]
        if len(lat):
            print(f"Latency (successful attempt, s): mean {lat.mean():.3f}, median {np.median(lat):.3f}, "
                  f"p95 {np.percentile(lat, 95):.3f}, max {lat.max():.3f} over {len(lat)} calls; "
                  f"{int((ans['attempts'] > 1).sum())} needed a retry")

        baseline = alignment_precision_recall_f1(int(q["n_correct"]), int(q["n_accepted_total"]), n_m)
        print(f"Baseline (fusion, no LLM): precision={baseline['precision']:.3f} "
              f"recall={baseline['recall']:.3f} f1={baseline['f1']:.4f}")
        accepted, top1_uri, correct = apply_answers(q, choice)
        t4 = table4(accepted, correct, n_m)
        print(f"\nEvery LLM answer taken as-is: precision={t4['precision']:.3f} recall={t4['recall']:.3f} "
              f"f1={t4['f1']:.4f} ({t4['f1'] - baseline['f1']:+.4f} vs baseline; "
              f"correct={t4['n_correct']}, accepted_total={t4['n_accepted_total']})")
        a2, _, c2 = enforce_one_to_one(q, accepted, top1_uri)
        t4b = table4(a2, c2, n_m)
        print(f"\nAfter the one-to-one constraint (final): precision={t4b['precision']:.3f} "
              f"recall={t4b['recall']:.3f} f1={t4b['f1']:.4f} ({t4b['f1'] - t4['f1']:+.4f} vs above, "
              f"{t4b['f1'] - baseline['f1']:+.4f} vs baseline; "
              f"correct={t4b['n_correct']}, accepted_total={t4b['n_accepted_total']})")
        dropped = int((accepted & ~a2).sum())
        lost = int((correct & ~c2).sum())
        print(f"  rejected {dropped} duplicate claimants, of which {lost} had been correct "
              f"({dropped - lost} were errors removed)")
        sys.exit(0)

    if "router" not in flags:
        raise SystemExit("--router=<router_fold<N>.npz> is required to select the calls")
    router = dict(np.load(flags["router"], allow_pickle=True))
    if len(router["router_score"]) != n_q:
        raise SystemExit(f"--router has {len(router['router_score'])} rows but --queries has {n_q}: "
                         f"mismatched fold pair")
    call_idx = np.where(router_call_mask(router))[0]

    # ---- dry run: selection counts only, no calls ----
    if "live" not in bool_flags:
        print(f"\nDry run: the router selects {len(call_idx)} queries "
              f"({int(q['accepted'][call_idx].sum())} accepted, {int((~q['accepted'][call_idx]).sum())} rejected). "
              f"No calls made; rerun with --live --save-answers=<file.npz>.")
        sys.exit(0)

    # ---- live: make the calls, save the answers ----
    if "save-answers" not in flags or not flags["save-answers"].endswith(".npz"):
        raise SystemExit("--live requires --save-answers=<file.npz>")
    if "base-url" not in flags or "dataset" not in flags:
        raise SystemExit("--live requires --base-url (the Rizzo Flow server) and --dataset (for the profiles)")
    url = flags["base-url"].rstrip("/") + LOCAL_PATH
    api_key = os.environ.get("RIZZO_API_KEY")   # optional: only if the server was started with one

    dataset_dir = Path(__file__).resolve().parent.parent / "data" / "datasets" / flags["dataset"]
    attrs = load_triples(dataset_dir / "attr_triples_1")
    attrs.update(load_triples(dataset_dir / "attr_triples_2"))
    rels = load_triples(dataset_dir / "rel_triples_1")
    rels.update(load_triples(dataset_dir / "rel_triples_2"))

    shortlist_uri = q["shortlist_uri"]
    save_path = Path(flags["save-answers"])
    if save_path.exists():
        prev = np.load(save_path)
        print(check_alignment(q, prev, "resumed --save-answers"))
        choice, confidence = prev["choice"].copy(), prev["confidence"].copy()
        latency_s, attempts = prev["latency_s"].copy(), prev["attempts"].copy()
        already = choice != -2
        n_skip = int(already[call_idx].sum())
        call_idx = call_idx[~already[call_idx]]
        print(f"Resuming from {save_path}: {n_skip} of the selected queries already have an answer, "
              f"{len(call_idx)} left to call")
    else:
        choice = np.full(n_q, -2, dtype=np.int64)
        confidence = np.zeros(n_q, dtype=np.float32)
        latency_s = np.full(n_q, np.nan)
        attempts = np.zeros(n_q, dtype=np.int8)

    def save():
        # written to a temporary file and then renamed, so an interrupted write never leaves a truncated file
        tmp_path = save_path.with_name(save_path.stem + ".tmp.npz")
        np.savez_compressed(tmp_path, choice=choice, confidence=confidence, model=MODEL,
                            latency_s=latency_s, attempts=attempts, query_uri=q["query_uri"])
        os.replace(tmp_path, save_path)

    # one request at a time: the Rizzo Flow server answers one request at a time (thesis 5.5.2)
    print(f"\n=== LIVE: {len(call_idx)} calls, endpoint={url}, top-{topk} shortlist ===")
    n_failed = 0
    for count, i in enumerate(call_idx, 1):
        state, question = build_state_and_question(q["query_uri"][i], list(shortlist_uri[i, :topk]), attrs, rels)
        meta = {}
        try:
            resp = call_systemone(url, api_key, state, question, meta=meta)
            choice[i], confidence[i] = choice_and_confidence(resp, topk)
            latency_s[i], attempts[i] = meta["latency_s"], meta["attempts"]
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            n_failed += 1
            print(f"  !! query {i} failed after retries ({e}), left unanswered (-2), continuing")
        if count % 20 == 0 or count == len(call_idx):
            save()
            print(f"  ... {count}/{len(call_idx)} done ({n_failed} failed so far), saved to {save_path}")

    save()
    if n_failed:
        print(f"\n{n_failed} quer{'y' if n_failed == 1 else 'ies'} failed after retries; rerun the same "
              f"command to retry only those.")
    print(f"\nAnswers saved to {save_path}. F1 with:\n"
          f"  python3 stage5_6_llm.py --queries={flags['queries']} --answers={save_path}")
