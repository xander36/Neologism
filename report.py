"""Exploration report: a Markdown account of one run, organised by Wiggins's
Rules / Traversal / Evaluation, written next to the run's JSON log.
"""
import re
import time
from collections import Counter, defaultdict

from ipa import to_ipa
from traversal import max_similarity

CHECK_NAMES = {
    "novel": "Novel (not an existing word)",
    "indivisible": "Indivisible",
    "independent": "Syntactically independent",
    "phonotactic": "Phonotactically well-formed",
    "open_class": "Open lexical class",
    "productive": "Productive (inflects cleanly)",
}


def _reason_type(reason):
    """Collapse a specific reason into its general kind for counting."""
    r = re.sub(r"'[^']*'|/[^/]*/|-?\d+\.\d+|\b[a-z]+\+[a-z]+\b", "…", reason)
    r = re.sub(r"(prefix|suffix) \S+", r"\1 …", r)
    r = re.sub(r"^\S+ \+ -y$", "… + -y", r)
    return r


def op_family(op):
    """Group operator chains: 'crossover+sub+ins' -> 'crossover + 2–4 mutations'."""
    if not op:
        return "seed"
    if op.startswith(("init", "explore", "immigrant", "copy")):
        return {"explore": "fresh word (exploring)"}.get(op, op)
    parts = op.split("+")
    cx = "crossover" in parts
    n = len([p for p in parts if p != "crossover"])
    muts = "" if n == 0 else f"1 mutation ({parts[-1]})" if n == 1 else "2–4 mutations"
    return " + ".join(x for x in ("crossover" if cx else "", muts) if x)


def _lineage(word, archive, depth=0, max_depth=8):
    """Indented ancestry lines for a word, following its first parent chain
    (and both parents of a crossover)."""
    c = archive.get(word)
    pad = "  " * depth
    if c is None:
        return [f"{pad}- `{word}` (not kept)"]
    fit = "" if c.fit is None else f", fit {c.fit:.2f}"
    valid = "valid" if c.rules.valid else "invalid"
    line = f"{pad}- `{word}` — gen {c.born}, {c.op or 'seed'}, {valid}{fit}"
    if depth >= max_depth or not c.parents:
        return [line + (" …" if c.parents else "")]
    out = [line]
    # Follow both crossover parents near the top, then only the first parent.
    for p in (c.parents if depth < 2 else c.parents[:1]):
        out += _lineage(p, archive, depth + 1, max_depth)
    return out


def _ancestors(word, archive, seen=None):
    seen = set() if seen is None else seen
    c = archive.get(word)
    if c is None:
        return seen
    for p in c.parents:
        if p not in seen:
            seen.add(p)
            _ancestors(p, archive, seen)
    return seen


def build(state, args, finalists, judge, seconds, json_path):
    A = state.archive
    cands = list(A.values())
    valid = [c for c in cands if c.rules.valid]
    judged = [c for c in valid if c.fit is not None]
    H = state.history
    stopped_early = H and H[-1]["generation"] < args.generations
    L = []
    add = L.append

    add(f"# Exploration report: “{args.concept}”\n")
    add(f"*{time.strftime('%Y-%m-%d %H:%M')} · log: `{json_path}`*\n")

    # ---------------------------------------------------------------- summary
    add("## Summary\n")
    best = finalists[0][0] if finalists else None
    add(f"- **Judge:** {args.judge}" + (f" (effort {args.effort})" if args.judge == "llm" else ""))
    add(f"- **Part of speech:** {args.pos}")
    add(f"- **Search:** population {args.population} × {H[-1]['generation'] if H else 0} generations"
        + (" (stopped early)" if stopped_early else "")
        + f", seed {args.seed if args.seed is not None else 'random'}")
    add(f"- **Fitness:** {args.w_fit:.2f} × concept fit + {1 - args.w_fit:.2f} × pronounceability; "
        f"pronounceability threshold {args.min_pron}")
    add(f"- **Explored:** {len(cands)} distinct words, {len(valid)} valid "
        f"({100 * len(valid) / max(1, len(cands)):.0f}%), {judge.calls} judge calls, {seconds:.1f}s")
    if best:
        add(f"- **Best word:** **{best.word}** {to_ipa(best.word)} ({best.pos}) — fitness {best.fitness:.3f}; "
            f"“{best.reason}”")
    add("")

    # ------------------------------------------------------------------ rules
    add("## R — Rules: what was rejected and why\n")
    add("Each word can fail several rules, so the counts overlap.\n")
    add("| Rule | Words failing | Share of all words |")
    add("|---|---:|---:|")
    fails = Counter(k for c in cands for k, ok in c.rules.checks.items() if not ok)
    for k, name in CHECK_NAMES.items():
        add(f"| {name} | {fails.get(k, 0)} | {100 * fails.get(k, 0) / max(1, len(cands)):.0f}% |")
    add("")
    kinds = Counter(_reason_type(r) for c in cands for r in c.rules.reasons)
    if kinds:
        add("Most common specific reasons:\n")
        for r, n in kinds.most_common(10):
            add(f"- {r} — {n}")
        add("")
    examples = [c for c in sorted(cands, key=lambda c: -c.rules.pron) if not c.rules.valid][:8]
    if examples:
        add("Most English-like words that were still rejected:\n")
        add("| Word | Pron. log-lik | Reasons |")
        add("|---|---:|---|")
        for c in examples:
            add(f"| {c.word} | {c.rules.pron_raw:.2f} | {'; '.join(c.rules.reasons)} |")
        add("")

    # -------------------------------------------------------------- traversal
    add("## T — Traversal: how the search moved\n")
    add("| Gen | New words | New valid | Valid in pop. | Survivors | Best fitness | Mean fitness | Best new word | Top 3 so far |")
    add("|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for h in H:
        top3 = ", ".join(w for w, _ in h["top"][:3])
        add(f"| {h['generation']} | {h.get('new_words', '')} | {h.get('new_valid', '')} | "
            f"{h['valid_in_population']}/{h['population']} | {h.get('survivors_from_last', '')} | "
            f"{h['best_fitness']:.3f} | {h['mean_fitness']:.3f} | {h.get('best_new') or '—'} | {top3} |")
    add("")

    if any("exploration" in h for h in H):
        add("### Reacting to the judge\n")
        add("After each round the search sets an exploration level from 0 (refine around liked words) "
            "to 1 (explore far from everything judged). A poor round best (below "
            f"{getattr(args, 'dislike_below', 0.4) * 10:g}/10) raises it, a good one "
            f"(at least {getattr(args, 'like_at', 0.7) * 10:g}/10) lowers it. Disliked words are never parents, "
            "and new candidates resembling them are discarded before judging. *Fresh* counts new words "
            "sampled far from all judged words; *Repelled* counts candidates discarded for resembling "
            "a disliked word; *Similarity* is how much the round's words resemble earlier rounds' "
            "(letter n-gram overlap, 0–1).\n")
        add("| Gen | Exploration used | Fresh | Repelled | Ratings this round (0–10) | Similarity to earlier rounds | Next step |")
        add("|---:|---:|---:|---:|---|---:|---|")
        shown_before = []
        for h in H:
            g = h["generation"]
            words = [c.word for c in cands if c.born == g and c.fit is not None]
            sim = (sum(max_similarity(w, shown_before) for w in words) / len(words)
                   if words and shown_before else None)
            shown_before += words
            ratings = ", ".join(f"{r * 10:g}" for r in sorted(h.get("round_ratings", []), reverse=True)) or "—"
            add(f"| {g} | {h['exploration']:.2f} | {h.get('fresh_words', 0)} | {h.get('repelled', 0)} | "
                f"{ratings} | {'—' if sim is None else f'{sim:.2f}'} | {h.get('next_plan', '')} |")
        add("")
    # When did the final best appear, and did the best improve late?
    if best:
        add(f"The final best word, **{best.word}**, was first made in generation {best.born} by "
            f"{op_family(best.op)}.")
    improvements = [h["generation"] for i, h in enumerate(H) if i and h["best_fitness"] > H[i - 1]["best_fitness"]]
    if improvements:
        add(f"Best fitness improved in generation(s) {', '.join(map(str, improvements))}; "
            f"last improvement in generation {improvements[-1]}.")
    else:
        add("Best fitness never improved on the initial population.")
    add("")

    add("### Variation operators\n")
    add("Which ways of making new words produced valid ones. Finalist ancestors counts how many of "
        "the finalists have at least one ancestor (or themselves) made this way.\n")
    finalist_words = [c.word for c, _ in finalists]
    lineage_ops = defaultdict(int)
    for w in finalist_words:
        ops = {op_family(A[a].op) for a in _ancestors(w, A) | {w} if a in A}
        for op in ops:
            lineage_ops[op] += 1
    by_op = defaultdict(list)
    for c in cands:
        by_op[op_family(c.op)].append(c)
    add("| Operator | Words made | Valid | Valid rate | Mean fitness (valid) | Finalist ancestors |")
    add("|---|---:|---:|---:|---:|---:|")
    for op, cs in sorted(by_op.items(), key=lambda kv: -len(kv[1])):
        v = [c for c in cs if c.rules.valid]
        mf = f"{sum(c.fitness for c in v) / len(v):.3f}" if v else "—"
        add(f"| {op} | {len(cs)} | {len(v)} | {100 * len(v) / len(cs):.0f}% | {mf} | {lineage_ops.get(op, 0)} |")
    add("")

    # ------------------------------------------------------------- evaluation
    add("## E — Evaluation: what the judge rewarded\n")
    if judged:
        buckets = Counter(min(9, int(c.fit * 10)) for c in judged)
        add(f"{len(judged)} valid words were judged. Distribution of concept-fit scores:\n")
        add("| Fit | Words |")
        add("|---|---:|")
        for b in range(10):
            if buckets.get(b):
                add(f"| {b / 10:.1f}–{(b + 1) / 10:.1f} | {buckets[b]} {'▇' * min(40, buckets[b])} |")
        add("")
        top = sorted(judged, key=lambda c: -c.fit)[:6]
        low = sorted(judged, key=lambda c: c.fit)[:4]
        add("Highest rated:\n")
        for c in top:
            add(f"- **{c.word}** {to_ipa(c.word)} — {c.fit:.2f}: {c.reason}")
        add("\nLowest rated:\n")
        for c in low:
            add(f"- **{c.word}** {to_ipa(c.word)} — {c.fit:.2f}: {c.reason}")
        add("")
    else:
        add("No valid words were judged.\n")

    # -------------------------------------------------------------- finalists
    add("## Finalists\n")
    if not finalists:
        add("No word passed every rule and the dictionary check.\n")
    else:
        add("| # | Word | IPA | POS | Fit | Pron. | Fitness | You | Dictionary | Judge's reason |")
        add("|---:|---|---|---|---:|---:|---:|---:|---|---|")
        for i, (c, status) in enumerate(finalists, 1):
            h = getattr(c, "human", None)
            add(f"| {i} | **{c.word}** | {to_ipa(c.word)} | {c.pos} | {c.fit:.2f} | {c.rules.pron:.2f} | "
                f"{c.fitness:.3f} | {'' if h is None else f'{h * 10:g}'} | {status} | {c.reason} |")
        add("")
        add("### How the top finalists were reached\n")
        for c, _ in finalists[:3]:
            add(f"**{c.word}**\n")
            L.extend(_lineage(c.word, A))
            add("")
    return "\n".join(L) + "\n"
