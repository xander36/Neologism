"""T — Traversal of the space of letter strings (Wiggins, 2006).

A genetic algorithm that reacts to the judge:
  initialise  stochastic letter combinations: samples from the letter-trigram
              model in pronounceability.py (English-like) mixed with uniformly
              random strings
  vary        letter substitution / insertion / deletion / swap, regrowing a
              tail from the trigram model, and one-point crossover
  select      tournament selection; elites must be well rated
  adapt       an exploration level e in [0, 1] is set from the judge's last
              ratings. When the best new word was rated badly, e rises: more
              of the next generation are fresh words far from everything
              already judged, and the rest are mutated more heavily. When a
              word was rated well, e falls and the search refines around it.
  avoid       words the judge disliked are never used as parents or elites,
              and new candidates that look like a disliked word are discarded
              before the judge sees them.

Fitness = w_fit * concept fit + (1 - w_fit) * pronounceability for words
that pass every rule; words that break a rule get a small fitness from
their pronounceability alone, so the search can still climb toward validity.
The judge is called only on new valid words, in one batch per generation.
"""
import random
import string
from collections import Counter
from dataclasses import dataclass, field

import pronounceability as P
import rules

LETTERS = string.ascii_lowercase
VOWELS = "aeiou"
CONSONANTS = "".join(c for c in LETTERS if c not in VOWELS)

# Next-letter distributions from the trigram counts: context -> (letters, weights)
_NEXT = {}
for tri, n in P.counts.items():
    _NEXT.setdefault(tri[:2], ([], []))
    _NEXT[tri[:2]][0].append(tri[2])
    _NEXT[tri[:2]][1].append(n)


def sample_markov(rng, prefix="", max_len=9, temperature=1.0):
    """Grow a word letter by letter from the trigram model, starting from prefix."""
    s = "^^" + prefix
    while len(s) - 2 < max_len:
        letters, weights = _NEXT.get(s[-2:], (list(LETTERS), [1] * 26))
        if temperature != 1.0:
            weights = [w ** (1 / temperature) for w in weights]
        ch = rng.choices(letters, weights)[0]
        if ch == "$":
            break
        s += ch
    return s[2:]


def sample_random(rng):
    n = rng.randint(3, 8)
    return "".join(rng.choice(LETTERS) for _ in range(n))


def mutate(word, rng):
    w = list(word)
    op = rng.choice(["sub", "sub", "ins", "del", "swap", "regrow"])
    i = rng.randrange(len(w)) if w else 0
    if op == "sub" and w:
        pool = VOWELS if w[i] in VOWELS else CONSONANTS
        w[i] = rng.choice(pool if rng.random() < 0.8 else LETTERS)
    elif op == "ins":
        w.insert(rng.randrange(len(w) + 1), rng.choice(LETTERS))
    elif op == "del" and len(w) > 3:
        del w[i]
    elif op == "swap" and len(w) > 1:
        j = min(i + 1, len(w) - 1)
        w[i], w[j] = w[j], w[i]
    elif op == "regrow":
        keep = rng.randint(1, max(1, len(w) - 1))
        return sample_markov(rng, "".join(w[:keep]), max_len=10, temperature=1.3) or word, "regrow"
    return "".join(w), op


def crossover(a, b, rng):
    i = rng.randint(1, max(1, len(a) - 1))
    j = rng.randint(1, max(1, len(b) - 1))
    return a[:i] + b[j:]


def _grams(word):
    p = "^" + word + "$"
    return {p[i:i + 2] for i in range(len(p) - 1)} | {p[i:i + 3] for i in range(len(p) - 2)}


def similarity(a, b):
    """Overlap of letter bigrams and trigrams (Jaccard, 0–1), with word edges marked."""
    ga, gb = _grams(a), _grams(b)
    return len(ga & gb) / len(ga | gb)


def max_similarity(word, others):
    return max((similarity(word, o) for o in others), default=0.0)


@dataclass
class Candidate:
    word: str
    rules: rules.RuleResult
    fit: float = None
    reason: str = ""
    pos: str = None
    fitness: float = 0.0
    born: int = 0
    op: str = ""        # how it was made: init-markov, init-random, sub, ins, del, swap, regrow, crossover, explore, ...
    parents: tuple = ()  # the words it was made from


@dataclass
class GAConfig:
    population: int = 40
    generations: int = 15
    elite: int = 4
    tournament: int = 3
    mutation_rate: float = 0.9
    crossover_rate: float = 0.3
    random_init_frac: float = 0.3
    w_fit: float = 0.7
    pos: str = "any"
    min_pron: float = rules.DEFAULT_MIN_PRON
    max_judge_batch: int = 25
    seed: int = None
    # Reacting to the judge.
    adaptive: bool = True
    dislike_below: float = 0.4   # fit below this: disliked (avoided)
    like_at: float = 0.7         # fit at or above this: liked (refined around)
    repel_similarity: float = 0.4  # discard candidates at least this similar to a disliked word
    explore_start: float = 0.5


@dataclass
class GAState:
    archive: dict = field(default_factory=dict)  # word -> Candidate (every word evaluated)
    history: list = field(default_factory=list)  # per-generation log


def run(concept, judge, cfg, on_generation=None, should_stop=None):
    rng = random.Random(cfg.seed)
    st = GAState()
    gen_new = {}  # generation -> new Candidates made that generation
    explore = cfg.explore_start

    def judged():
        return [c for c in st.archive.values() if c.fit is not None]

    def disliked():
        return [c.word for c in judged() if c.fit < cfg.dislike_below]

    def evaluate(words, gen, origins=None):
        new = []
        for w in dict.fromkeys(words):
            if w and w not in st.archive:
                op, parents = (origins or {}).get(w, ("", ()))
                st.archive[w] = Candidate(w, rules.check(w, cfg.pos, cfg.min_pron), born=gen,
                                          op=op, parents=parents)
                new.append(st.archive[w])
        to_judge = [c for c in new if c.rules.valid]
        if len(to_judge) > cfg.max_judge_batch:
            # Show a varied batch: greedily pick words unlike those already picked
            # (and unlike disliked words), starting from the most English-like.
            to_judge.sort(key=lambda c: -c.rules.pron)
            avoid = disliked()
            picked = [to_judge.pop(0)]
            while len(picked) < cfg.max_judge_batch:
                nxt = max(to_judge, key=lambda c: 0.3 * c.rules.pron
                          - max_similarity(c.word, [p.word for p in picked] + avoid))
                to_judge.remove(nxt)
                picked.append(nxt)
            overflow, to_judge = to_judge, picked
        else:
            overflow = []
        if to_judge:
            scores = judge.score([c.word for c in to_judge])
            for c in to_judge:
                c.fit, c.reason, c.pos = scores[c.word]
        for c in overflow:  # leave unjudged; can be made again later
            st.archive.pop(c.word)
        for c in new:
            if c.word not in st.archive:
                continue
            if c.rules.valid:
                c.fitness = cfg.w_fit * c.fit + (1 - cfg.w_fit) * c.rules.pron
            else:
                c.fitness = 0.1 * c.rules.pron
        gen_new.setdefault(gen, []).extend(c for c in new if c.word in st.archive)
        return [st.archive[w] for w in dict.fromkeys(words) if w in st.archive]

    def fresh_words(n, temperature, gen_avoid, max_tries=1500):
        """Sample n new valid words that are unlike every word already judged, so
        an exploring round shows the judge a full batch of genuinely new words."""
        out, tries = {}, 0
        while len(out) < n and tries < max_tries:
            tries += 1
            w = sample_markov(rng, max_len=rng.randint(4, 9), temperature=temperature)
            if not (3 <= len(w) <= 10) or w in st.archive or w in out:
                continue
            # Early tries insist on distance; later ones relax so we always get n.
            limit = 0.25 + 0.5 * tries / max_tries
            if max_similarity(w, gen_avoid) > limit:
                continue
            if not rules.check(w, cfg.pos, cfg.min_pron).valid:
                continue
            out[w] = ("explore", ())
        return out

    # Initial population: stochastic letter combinations.
    init = {}
    while len(init) < cfg.population:
        if rng.random() < cfg.random_init_frac:
            w, op = sample_random(rng), "init-random"
        else:
            w, op = sample_markov(rng), "init-markov"
        if 3 <= len(w) <= 10 and w not in init:
            init[w] = (op, ())
    # Most random strings break a rule, so make sure the first round gives the
    # judge a full batch: swap invalid seeds for valid, mutually different ones.
    want = min(cfg.max_judge_batch, cfg.population)
    n_valid = sum(rules.check(w, cfg.pos, cfg.min_pron).valid for w in init)
    if n_valid < want:
        invalid = [w for w in init if not rules.check(w, cfg.pos, cfg.min_pron).valid]
        extra = fresh_words(want - n_valid, 1.0, [])
        for old, (w, _) in zip(invalid, extra.items()):
            del init[old]
            init[w] = ("init-markov", ())
    pop = evaluate(sorted(init), 0, init)
    adapt_note = "initial population"
    n_fresh = n_repelled = 0

    for gen in range(cfg.generations + 1):
        pop.sort(key=lambda c: -c.fitness)
        valid = [c for c in pop if c.rules.valid]
        best_all = sorted((c for c in st.archive.values() if c.rules.valid), key=lambda c: -c.fitness)
        made = gen_new.get(gen, [])
        made_valid = [c for c in made if c.rules.valid]
        rated_now = [c.fit for c in made if c.fit is not None]
        feedback = max(rated_now) if rated_now else None
        log = {
            "generation": gen,
            "population": len(pop),
            "valid_in_population": len(valid),
            "best_fitness": round(pop[0].fitness, 4),
            "mean_fitness": round(sum(c.fitness for c in pop) / len(pop), 4),
            "mean_fit_valid": round(sum(c.fit for c in valid) / len(valid), 4) if valid else None,
            "archive_size": len(st.archive),
            "archive_valid": len(best_all),
            "judge_calls": judge.calls,
            "top": [(c.word, round(c.fitness, 3)) for c in best_all[:10]],
            "new_words": len(made),
            "new_valid": len(made_valid),
            "rule_failures": dict(Counter(k for c in made for k, ok in c.rules.checks.items() if not ok)),
            "operators": dict(Counter(c.op for c in made)),
            "operators_valid": dict(Counter(c.op for c in made_valid)),
            "best_new": (max(made_valid, key=lambda c: c.fitness).word if made_valid else None),
            "survivors_from_last": sum(1 for c in pop if c.born < gen),
            # How this generation was made, and the judge's reaction to it.
            "exploration": round(explore, 2),
            "how_made": adapt_note,
            "fresh_words": n_fresh,
            "repelled": n_repelled,
            "round_best_fit": None if feedback is None else round(feedback, 2),
            "round_ratings": [round(f, 2) for f in rated_now],
            "disliked_total": len(disliked()),
        }

        # ---- React to this round's ratings: set exploration for the next generation.
        if cfg.adaptive and feedback is not None:
            if feedback < cfg.dislike_below:
                explore = min(1.0, explore + 0.35)
                adapt_note = f"best rating {feedback * 10:.0f}/10 was poor: exploring far from it"
            elif feedback >= cfg.like_at:
                explore = max(0.05, explore - 0.35)
                adapt_note = f"best rating {feedback * 10:.0f}/10 was good: refining around it"
            else:
                explore += (0.4 - explore) * 0.5
                adapt_note = f"best rating {feedback * 10:.0f}/10 was middling: mixed search"
        elif cfg.adaptive:
            explore = min(1.0, explore + 0.15)
            adapt_note = "nothing new to rate: widening the search"
        log["next_exploration"] = round(explore, 2)
        log["next_plan"] = adapt_note

        st.history.append(log)
        if on_generation:
            on_generation(log)
        if gen == cfg.generations or (should_stop and should_stop()):
            break

        # ---- Build the next generation.
        bad = set(disliked()) if cfg.adaptive else set()
        e = explore if cfg.adaptive else 0.0
        # Parents: never disliked words. Elites: only well-rated words.
        parents_pool = [c for c in pop if c.word not in bad] or None
        elites = [c.word for c in pop if c.fit is not None and c.fit >= cfg.dislike_below][:cfg.elite]
        if cfg.adaptive and e > 0.7:
            elites = [w for w in elites if st.archive[w].fit >= cfg.like_at]
        children = list(elites)
        seen = set(children)
        origins = {}

        # Fresh words far from everything judged so far: more when ratings are poor.
        slots = cfg.population - len(children)
        n_fresh = round(slots * (0.75 * e if parents_pool else 1.0))
        all_judged = [c.word for c in judged()]
        fresh = fresh_words(n_fresh, temperature=1.0 + 0.3 * e, gen_avoid=all_judged)
        for w, origin in fresh.items():
            children.append(w)
            seen.add(w)
            origins[w] = origin
        n_fresh = len(fresh)

        # The rest by variation; poor ratings mean heavier mutation.
        bad_list = list(bad)
        n_repelled = attempts = 0

        def tournament():
            return max(rng.sample(parents_pool, min(cfg.tournament, len(parents_pool))),
                       key=lambda c: c.fitness)

        while parents_pool and len(children) < cfg.population and attempts < cfg.population * 60:
            attempts += 1
            a = tournament().word
            ops, parents = [], (a,)
            child = a
            if rng.random() < cfg.crossover_rate:
                b = tournament().word
                child, parents = crossover(a, b, rng), (a, b)
                ops.append("crossover")
            steps = 1 + sum(rng.random() < e for _ in range(3))  # 1–4 mutations
            if rng.random() < cfg.mutation_rate or child in seen or steps > 1:
                for _ in range(steps):
                    child, op = mutate(child, rng)
                    ops.append(op)
            if not (3 <= len(child) <= 10 and child.isalpha()) or child in seen:
                continue
            if bad_list and max_similarity(child, bad_list) >= cfg.repel_similarity:
                n_repelled += 1
                continue
            seen.add(child)
            children.append(child)
            origins[child] = ("+".join(ops) or "copy", parents)
        if len(children) < cfg.population:  # top up with fresh words if variation ran dry
            extra = fresh_words(cfg.population - len(children), 1.3, all_judged)
            children += [w for w in extra if w not in seen]
            origins.update(extra)
            n_fresh += len(extra)

        pop = evaluate(children, gen + 1, origins)
        if len(pop) < cfg.population // 2:  # one batch, so the judge is asked once
            extra = fresh_words(cfg.population // 2 - len(pop), 1.3, all_judged)
            pop += evaluate(list(extra), gen + 1, extra)
    return st
