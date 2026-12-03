"""E — Evaluation of how well a candidate word fits the concept (Wiggins, 2006).

Three interchangeable judges, each returning {word: (score 0–1, reason, pos)},
where pos is the open-class part of speech the word was judged as:
  LLMJudge            Claude rates a batch of candidates against the concept.
  SoundSymbolismJudge A transparent algorithmic baseline (no API needed).
  HumanJudge          A person rates candidates at the terminal.

Also: verify_with_dictionary_api(), the final novelty check against an
online dictionary.
"""
import json
import math

import requests

from ipa import to_ipa


class LLMJudge:
    """Batch-scores candidates with Claude. Scores are cached per word."""

    MODEL = "claude-opus-5-5"

    def __init__(self, concept, pos="any", effort="low"):
        import anthropic
        self.anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.concept = concept
        self.pos = pos
        self.effort = effort
        self.calls = 0

    SCHEMA = {
        "type": "object",
        "properties": {
            "ratings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "word": {"type": "string"},
                        "pos": {"type": "string", "enum": ["noun", "verb", "adjective", "adverb"]},
                        "score": {"type": "integer"},
                        "reason": {"type": "string"},
                    },
                    "required": ["word", "pos", "score", "reason"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["ratings"],
        "additionalProperties": False,
    }

    def score(self, words):
        listing = "\n".join(f"- {w} {to_ipa(w)}" for w in words)
        if self.pos == "any":
            pos_rule = ("For each candidate, choose the open-class part of speech (noun, verb, "
                        "adjective or adverb) the concept calls for, and judge it in that role.")
        else:
            pos_rule = f"The word will be a {self.pos}; judge it in that role and report pos as {self.pos}."
        prompt = (
            "We are coining a new English word for this concept. It must be a single free morpheme: "
            "one indivisible root that stands alone and takes ordinary affixes.\n\n"
            f"<concept>{self.concept}</concept>\n\n"
            "Rate each candidate below from 0 to 10 for how well it would work as the word "
            "for this concept. Consider:\n"
            "- sound symbolism: whether its sounds evoke the concept's qualities "
            "(size, texture, speed, mood, and so on)\n"
            "- associations: echoes of related English words help; echoes of unrelated or "
            "unfortunate words hurt\n"
            "- usability: whether an English speaker would find it easy to say, spell and remember\n\n"
            f"{pos_rule}\n\n"
            "Use the whole scale: most random candidates deserve 2–5; reserve 8–10 for words "
            "that feel apt. The IPA is an approximate intended reading. Give a reason of at "
            "most 15 words for each. Return every candidate exactly once, spelled as given.\n\n"
            f"Candidates:\n{listing}"
        )
        try:
            response = self.client.beta.messages.create(
                model=self.MODEL,
                max_tokens=16000,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                output_config={
                    "effort": self.effort,
                    "format": {"type": "json_schema", "schema": self.SCHEMA},
                },
                messages=[{"role": "user", "content": prompt}],
            )
        except self.anthropic.RateLimitError as e:
            raise RuntimeError(f"Rate limited by the Claude API: {e.message}") from e
        except self.anthropic.APIStatusError as e:
            raise RuntimeError(f"Claude API error {e.status_code}: {e.message}") from e
        except self.anthropic.APIConnectionError as e:
            raise RuntimeError("Could not reach the Claude API") from e
        self.calls += 1
        if response.stop_reason == "refusal":
            return {w: (0.0, "judge declined", self.pos) for w in words}
        text = next(b.text for b in response.content if b.type == "text")
        ratings = json.loads(text)["ratings"]
        out = {}
        for r in ratings:
            w = r["word"].strip().lower()
            if w in words:
                pos = r["pos"] if self.pos == "any" else self.pos
                out[w] = (max(0, min(10, r["score"])) / 10, r["reason"], pos)
        for w in words:  # anything the judge skipped
            out.setdefault(w, (0.0, "not rated by judge", self.pos))
        return out


class SoundSymbolismJudge:
    """Algorithmic baseline built on sound-symbolism findings (e.g. bouba/kiki,
    mil/mal). The concept is placed on five bipolar dimensions from keywords;
    the word is placed on the same dimensions from its letters; the score is
    their cosine similarity mapped to 0–1. Concepts with no keyword hits score
    0.5 (neutral), so this judge is a weak signal for abstract concepts."""

    DIMS = ["small", "sharp", "fast", "bright", "hard"]
    LEXICON = {
        "small": ({"tiny", "small", "little", "minute", "petite", "wee", "miniature", "slight",
                   "delicate", "baby", "light", "thin", "narrow", "micro"},
                  {"big", "huge", "large", "giant", "massive", "enormous", "vast", "heavy",
                   "bulky", "fat", "wide", "great", "immense", "deep"}),
        "sharp": ({"sharp", "spiky", "pointed", "angular", "cut", "harsh", "jagged", "crisp",
                   "sudden", "abrupt", "sting", "prick", "bitter", "sour", "anxious", "tense"},
                  {"round", "smooth", "curved", "gentle", "bubbly", "blob", "plump", "mellow",
                   "calm", "warm", "cozy", "cosy", "comfort", "sleepy", "lazy"}),
        "fast": ({"fast", "quick", "rapid", "sudden", "zip", "dart", "flicker", "flash",
                  "brief", "jump", "rush", "hurry", "excited", "burst"},
                 {"slow", "sluggish", "lingering", "drag", "linger", "drift", "long", "heavy",
                  "lazy", "sleepy", "patient", "waiting", "gradual"}),
        "bright": ({"bright", "light", "happy", "glow", "shine", "sparkle", "cheerful", "joy",
                    "glee", "sun", "clear", "fresh", "playful", "giggle"},
                   {"dark", "gloomy", "sad", "murky", "grim", "dread", "melancholy", "night",
                    "sorrow", "grief", "dull", "boring", "tired", "regret", "lonely"}),
        "hard": ({"hard", "rigid", "solid", "tough", "stiff", "rough", "metal", "stone",
                  "brittle", "crack", "clatter"},
                 {"soft", "fluffy", "mushy", "tender", "squishy", "silky", "gentle", "fuzzy",
                  "velvet", "warm", "cozy", "cosy", "pillow", "melt"}),
    }
    # Letter contributions to each dimension (+ = first pole).
    LETTER = {
        "i": dict(small=1, bright=1, fast=.5, sharp=.5), "e": dict(small=.7, bright=.7, fast=.3),
        "y": dict(small=.5, bright=.5),
        "a": dict(small=-.7, bright=-.2), "o": dict(small=-1, sharp=-1, bright=-.7, fast=-.5),
        "u": dict(small=-.8, sharp=-.8, bright=-1, fast=-.5),
        "k": dict(sharp=1, hard=1, fast=.5), "t": dict(sharp=1, hard=.7, fast=.7),
        "p": dict(sharp=.7, fast=.7, hard=.3), "z": dict(sharp=.7, fast=1, bright=.3),
        "x": dict(sharp=1, hard=.7), "q": dict(sharp=.7, hard=.7), "c": dict(sharp=.6, hard=.6),
        "s": dict(fast=.5, sharp=.3, hard=-.2), "f": dict(fast=.3, hard=-.3),
        "b": dict(sharp=-.7, small=-.3, hard=-.2), "d": dict(sharp=-.3, small=-.3),
        "g": dict(small=-.5, bright=-.5), "m": dict(sharp=-1, hard=-.8, fast=-.5),
        "l": dict(sharp=-.8, hard=-.8, bright=.3), "n": dict(sharp=-.5, hard=-.5),
        "w": dict(sharp=-.5, hard=-.7, fast=-.3), "r": dict(sharp=-.3, fast=-.2),
        "h": dict(hard=-.5), "v": dict(hard=-.3), "j": dict(fast=.3),
    }

    def __init__(self, concept, pos="any"):
        self.concept = concept
        self.pos = pos
        tokens = {t.strip(".,;:!?'\"()") for t in concept.lower().split()}
        self.cvec = [0.0] * len(self.DIMS)
        for d, dim in enumerate(self.DIMS):
            pos, neg = self.LEXICON[dim]
            self.cvec[d] = sum(1 for t in tokens if t in pos) - sum(1 for t in tokens if t in neg)
        self.calls = 0

    def _wvec(self, word):
        v = [0.0] * len(self.DIMS)
        for ch in word:
            for dim, x in self.LETTER.get(ch, {}).items():
                v[self.DIMS.index(dim)] += x
        v[self.DIMS.index("small")] += (5 - len(word)) * 0.3  # short words feel small and quick
        v[self.DIMS.index("fast")] += (5 - len(word)) * 0.3
        return v

    def score(self, words):
        self.calls += 1
        out = {}
        cn = math.sqrt(sum(x * x for x in self.cvec))
        for w in words:
            if cn == 0:
                out[w] = (0.5, "concept has no sound-symbolic keywords", self.pos)
                continue
            wv = self._wvec(w)
            wn = math.sqrt(sum(x * x for x in wv)) or 1.0
            cos = sum(a * b for a, b in zip(self.cvec, wv)) / (cn * wn)
            top = max(range(len(self.DIMS)), key=lambda d: abs(self.cvec[d] * wv[d]))
            out[w] = (0.5 + 0.5 * cos, f"strongest dimension: {self.DIMS[top]}", self.pos)
        return out


class HumanJudge:
    """Asks a person to rate each candidate 0–10 at the terminal."""

    def __init__(self, concept, pos="any"):
        self.concept = concept
        self.pos = pos
        self.calls = 0

    def score(self, words):
        self.calls += 1
        print(f"\nRate each word 0–10 for the concept: {self.concept}  (Enter skips = 5)")
        out = {}
        for w in words:
            while True:
                raw = input(f"  {w:12s} {to_ipa(w):16s} > ").strip()
                if raw == "":
                    out[w] = (0.5, "human: skipped", self.pos)
                    break
                try:
                    s = float(raw)
                    if 0 <= s <= 10:
                        out[w] = (s / 10, f"human: {s:g}/10", self.pos)
                        break
                except ValueError:
                    pass
                print("    enter a number from 0 to 10")
        return out


def make_judge(kind, concept, pos="any", effort="low"):
    if kind == "llm":
        return LLMJudge(concept, pos=pos, effort=effort)
    if kind == "sound":
        return SoundSymbolismJudge(concept, pos=pos)
    if kind == "human":
        return HumanJudge(concept, pos=pos)
    raise ValueError(f"unknown judge {kind!r}")


def verify_with_dictionary_api(word, timeout=10):
    """Look the word up in the Free Dictionary API (dictionaryapi.dev).
    Returns 'not found' (good: novel), 'found' (it exists) or 'unverified'."""
    try:
        r = requests.get(f"https://api.dictionaryapi.dev/api/v2/entries/en/{word}", timeout=timeout)
    except requests.RequestException:
        return "unverified"
    if r.status_code == 404:
        return "not found"
    if r.status_code == 200:
        return "found"
    return "unverified"
