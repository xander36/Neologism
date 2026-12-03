"""Coin a new English word (a free morpheme) for a concept.

    python generate.py "the smell of rain on dry earth"
    python generate.py "a tiny sharp spark of joy" --judge sound --pos noun
    python generate.py "to linger at a door before leaving" --pos verb --human-final

Pipeline (Wiggins, 2006):  R rules.py  ·  T traversal.py  ·  E evaluation.py
Each run is logged to runs/<timestamp>_<concept>.json.
"""
import argparse
import json
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path

import rules
import traversal
from evaluation import HumanJudge, make_judge, verify_with_dictionary_api
from ipa import to_ipa
from phonotactics import syllabified_ipa
import report


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def select_finalists(state, args, on_check=None):
    """Best valid words, kept diverse, rechecked for the assigned part of speech,
    and verified against the online dictionary. Returns [(Candidate, status)]."""
    ranked = sorted((c for c in state.archive.values() if c.rules.valid), key=lambda c: -c.fitness)
    finalists = []
    for c in ranked:
        if len(finalists) >= args.top:
            break
        # Keep the shortlist diverse: skip near-duplicates of a better finalist.
        if any(edit_distance(c.word, f.word) <= args.min_distance for f, _ in finalists):
            continue
        # Re-check productivity with the part of speech the judge assigned.
        if args.pos == "any" and c.pos in rules.OPEN_CLASSES:
            c.rules = rules.check(c.word, c.pos, args.min_pron)
            if not c.rules.valid:
                continue
        if on_check:
            on_check(c.word)
        status = "skipped" if args.no_dictionary_api else verify_with_dictionary_api(c.word)
        if status == "found":
            continue  # exists after all
        finalists.append((c, status))
    return finalists


def write_log(state, args, finalists, judge, seconds):
    Path("runs").mkdir(exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", args.concept.lower()).strip("-")[:40]
    out = Path("runs") / f"{time.strftime('%Y%m%d-%H%M%S')}_{slug}.json"
    record = {
        "concept": args.concept,
        "args": {k: v for k, v in vars(args).items() if not k.startswith("_")},
        "seconds": round(seconds, 1),
        "judge_calls": judge.calls,
        "history": state.history,
        "finalists": [
            {"word": c.word, "ipa": to_ipa(c.word), "pos": c.pos, "fit": c.fit, "reason": c.reason,
             "pron": c.rules.pron, "pron_raw": c.rules.pron_raw, "fitness": c.fitness,
             "forms": c.rules.forms, "dictionary_api": status, "human": getattr(c, "human", None)}
            for c, status in finalists
        ],
        "archive": [
            {"word": c.word, "born": c.born, "valid": c.rules.valid, "checks": c.rules.checks,
             "reasons": c.rules.reasons, "pron_raw": round(c.rules.pron_raw, 4),
             "fit": c.fit, "pos": c.pos, "fitness": round(c.fitness, 4),
             "op": c.op, "parents": list(c.parents), "reason": c.reason}
            for c in state.archive.values()
        ],
    }
    out = getattr(args, "_log_path", None) or out  # re-saves (e.g. after human ratings) overwrite
    args._log_path = out
    out.write_text(json.dumps(record, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    md = out.with_suffix(".md")
    md.write_text(report.build(state, args, finalists, judge, seconds, out), encoding="utf-8")
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("concept", help="what the new word should mean")
    ap.add_argument("--judge", choices=["llm", "sound", "human"], default="llm",
                    help="concept-fit evaluator used during search (default: llm)")
    ap.add_argument("--pos", choices=["any", "noun", "verb", "adjective", "adverb"], default="any",
                    help="open-class part of speech; 'any' lets the LLM judge choose")
    ap.add_argument("--generations", type=int, default=15)
    ap.add_argument("--population", type=int, default=40)
    ap.add_argument("--w-fit", type=float, default=0.7, help="weight of concept fit vs pronounceability")
    ap.add_argument("--min-pron", type=float, default=rules.DEFAULT_MIN_PRON,
                    help="minimum spelling log-likelihood (pronounceability.py)")
    ap.add_argument("--effort", choices=["low", "medium", "high"], default="low", help="LLM judge effort")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--min-distance", type=int, default=2,
                    help="finalists must differ from each other by more than this many edits")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--no-dictionary-api", action="store_true", help="skip the online dictionary check")
    ap.add_argument("--human-final", action="store_true", help="rate the finalists yourself at the end")
    args = ap.parse_args()

    judge = make_judge(args.judge, args.concept, pos=args.pos, effort=args.effort)
    cfg = traversal.GAConfig(population=args.population, generations=args.generations,
                             w_fit=args.w_fit, pos=args.pos, min_pron=args.min_pron, seed=args.seed)
    if args.judge == "human":
        cfg.max_judge_batch = 8  # keep each round of human rating short

    print(f"Concept: {args.concept}\nJudge: {args.judge}   POS: {args.pos}   "
          f"population {cfg.population} x {cfg.generations} generations\n")

    def progress(log):
        top = ", ".join(w for w, _ in log["top"][:3])
        print(f"gen {log['generation']:3d}  valid {log['valid_in_population']:3d}/{log['population']}  "
              f"best {log['best_fitness']:.3f}  mean {log['mean_fitness']:.3f}  "
              f"archive {log['archive_valid']:4d}  top: {top}")

    t0 = time.time()
    state = traversal.run(args.concept, judge, cfg, on_generation=progress)

    finalists = select_finalists(state, args)

    if args.human_final and finalists:
        human = HumanJudge(args.concept).score([c.word for c, _ in finalists])
        for c, _ in finalists:
            c.human = human[c.word][0]
        finalists.sort(key=lambda x: -(0.5 * x[0].fitness + 0.5 * x[0].human))

    print(f"\nTop {len(finalists)} words for: {args.concept}\n")
    print(f"{'word':11s} {'IPA (approx.)':17s} {'pos':9s} {'fit':>4s} {'pron':>5s} {'fitness':>7s}  dict-API     forms / reason")
    for c, status in finalists:
        forms = ", ".join(c.rules.forms.values())
        h = f"  human {c.human:.1f}" if hasattr(c, "human") else ""
        print(f"{c.word:11s} {syllabified_ipa(c.word):17s} {c.pos or '':9s} {c.fit:4.2f} {c.rules.pron:5.2f} "
              f"{c.fitness:7.3f}  {status:11s}  [{forms}]{h}\n{'':74s}{c.reason}")

    out = write_log(state, args, finalists, judge, time.time() - t0)
    print(f"\n{len(state.archive)} words evaluated, {judge.calls} judge calls, "
          f"{time.time() - t0:.1f}s.")
    print(f"Log: {out}")
    print(f"Exploration report: {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
