# English word generator

Coins a new English word (a free morpheme) for a concept. The design follows
Wiggins's (2006) framework for creative systems: Rules, Traversal and Evaluation.

```
pip install -r requirements.txt
python gui.py                                                         # desktop app
python generate.py "the smell of rain on dry earth"                  # LLM judge (needs ANTHROPIC_API_KEY)
python generate.py "a tiny sharp sudden spark of joy" --judge sound   # algorithmic judge, no API
python generate.py "to linger at a door before leaving" --pos verb --human-final
```

| Part | File | What it does |
|---|---|---|
| **R** Rules | `rules.py` | Hard constraints: novelty, plus the five free-morpheme constraints below |
| | `pronounceability.py` | Letter-trigram spelling likelihood trained on CMUdict (unchanged) |
| | `phonotactics.py`, `ipa.py` | Approximate IPA; English onset/nucleus/coda legality; maximal-onset syllabification |
| **T** Traversal | `traversal.py` | Genetic algorithm over letter strings |
| **E** Evaluation | `evaluation.py` | Concept-fit judges (LLM, sound symbolism, human) and an online dictionary check |
| | `generate.py` | Command-line entry point; writes a run log and exploration report to `runs/` |
| | `gui.py` | Desktop app (tkinter): settings, live fitness chart, results with details and your ratings, rule checker, every evaluated word, the run's report |
| | `report.py` | Builds the Markdown exploration report for a run |

## Rules

A word is valid only if it passes every check (`RuleResult.checks`):

| Check | Implementation |
|---|---|
| novel | Not in CMUdict, the top 40k `wordfreq` words, or any word with Zipf frequency ≥ 1.0. Finalists are also looked up in the Free Dictionary API (dictionaryapi.dev). |
| indivisible | Rejects any prefix + stem or stem + suffix (stem ≥ 3 letters), plural-looking *-s/-es*, compounds of two common words, and blends containing a common word of 4+ letters. |
| independent | 3–10 letters and not itself a bound affix. |
| phonotactic | Legal onsets, medial clusters and codas on the IPA form, **and** spelling likelihood ≥ `--min-pron` (default −3.0, about the 5th percentile of common English words). |
| open_class | Fixed by `--pos`, or with `--pos any` the LLM judge assigns noun, verb, adjective or adverb. |
| productive | Inflected forms for the part of speech (noun *-s*; verb *-s, -ed, -ing*; adjective *-er, -est, -ly*) must be English-like, phonotactically legal and not existing words. With `--pos any`, *-s, -ed, -ing* are checked during search and finalists are rechecked against the part of speech the judge assigned. |

The phonotactic check flags 0.9% of the 5,000 most common English words. Nearly
all of those are silent-letter spellings (*sign, bomb, column*), acronyms or
*-ism* words.

## Traversal

- **Initial population:** 70% samples from the trigram model, 30% uniformly random letter strings.
- **Variation:** substitute, insert, delete or swap letters; regrow the tail from the trigram model; one-point crossover.
- **Selection:** tournament selection with elitism.
- **Fitness:**
  - Valid words: `w_fit · fit + (1 − w_fit) · pronounceability`.
  - Invalid words: `0.1 · pronounceability`, so the search can climb toward validity.
- **Judging:** the judge sees only new valid words, at most 25 per generation, in a single batch, and each word is judged once.

## Reacting to the judge

The search adapts to the judge's ratings, which matters most when you are the judge.

- **Exploration level:** after each round it sets a level from 0 to 1, starting at 0.5.
  - If the round's best rating is below 4/10, the level rises by 0.35, to at most 1.
  - If the best rating is 7/10 or more, it falls by 0.35, to at least 0.05.
  - Ratings in between move it halfway toward 0.4.
- **What the level does:**
  - A high level replaces up to 75% of the next generation with fresh words. These are valid words sampled from the trigram model to be unlike every word judged so far.
  - The remaining children get 1–4 mutations instead of one.
  - At a low level the search refines with small changes around the words you liked.
- **Disliked words** (below 4/10) are never used as parents or kept as elites. New candidates that share 40% or more of their letter bigrams and trigrams with a disliked word are thrown out before you see them.
- **Each round is varied:** when there are more candidates than fit in a round, the batch is picked to be as unlike each other, and the disliked words, as possible. The first round is filled with valid words.

The *Reacting to the judge* section of each report lists, per round:
- the exploration level used;
- the fresh and discarded candidate counts;
- the ratings;
- how similar the round's words were to earlier rounds;
- the next step taken.

The Generate tab's chart plots the exploration level, and the rating window says why you're seeing those words.

In a simulated run with a judge that disliked everything, each round shared about 10% of its letter patterns with earlier rounds. With adaptation off (`GAConfig.adaptive = False`) the figure was about 50%.

## Evaluation (concept fit)

- `--judge llm`: Claude (`claude-opus-5-5`) rates each batch 0–10 for sound symbolism, associations and usability. It returns structured JSON and runs with server-side refusal fallback enabled. `--effort` sets the reasoning effort (default `low`).
- `--judge sound`: a transparent baseline. Keywords place the concept on five sound-symbolic dimensions (small, sharp, fast, bright, hard), letters place the word on the same dimensions, and the score is their cosine similarity. It scores 0.5 for concepts without those keywords.
- `--judge human`: you rate up to 8 new words per generation. In the GUI this is the default, with population 12 × 6 generations.
- `--human-final`: you rate the finalists, and your rating is averaged with their fitness.

The finalists are kept diverse: each must differ from every better-ranked
finalist by more than `--min-distance` edits.

## Run records

Every run, from the GUI or the command line, writes two files to `runs/`:

- **`<timestamp>_<concept>.json`**, the full log:
  - the arguments;
  - per-generation statistics: words made, how many were valid, rule failures, operators used, best and mean fitness;
  - the finalists;
  - every evaluated word, with its rule checks and reasons, the operator that made it and its parent words.
- **`<timestamp>_<concept>.md`**, the exploration report, organised by Rules, Traversal and Evaluation:
  - **R:** how often each rule rejected words, the most common reasons, and the most English-like words that were still rejected.
  - **T:** a table of each generation; when the best word appeared; how productive each variation operator was, and which operators appear in the finalists' ancestry.
  - **E:** the distribution of concept-fit scores, and the highest- and lowest-rated words with the judge's reasons.
  - **Finalists:** each one's family tree back to the seed words.

Ratings you give in the GUI are added to both files.

## Known limits

- **IPA is approximate.** It is rule-based General American with stress on the first syllable. It is shown to the judges and used for the phonotactic check, but it can misread irregular spellings.
- **Spelling-based checks.** Indivisibility and productivity work on spelling, not meaning. A word that only sounds like a compound can still pass.
