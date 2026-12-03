"""Approximate grapheme-to-IPA transcription for invented English words.

Rule-based (General American), used to show how a candidate is meant to be
read: to humans, and to the LLM judge. It is not used for scoring;
pronounceability is scored by pronounceability.py.
"""
import re

VOWELS = set("aeiouy")

# Longest graphemes first. Values: IPA, or None to resolve by context.
CONSONANT_GRAPHEMES = {
    "tch": "tʃ", "dge": "dʒ", "sch": "sk",
    "ch": "tʃ", "sh": "ʃ", "th": "θ", "ph": "f", "ng": "ŋ", "ck": "k",
    "qu": "kw", "wh": "w", "wr": "ɹ", "kn": "n", "gh": None, "dg": "dʒ",
    "b": "b", "c": None, "d": "d", "f": "f", "g": None, "h": "h", "j": "dʒ",
    "k": "k", "l": "l", "m": "m", "n": "n", "p": "p", "q": "k", "r": "ɹ",
    "s": "s", "t": "t", "v": "v", "w": "w", "x": None, "z": "z",
}
VOWEL_DIGRAPHS = {
    "eau": "oʊ", "igh": "aɪ",
    "ee": "i", "ea": "i", "oo": "u", "ou": "aʊ", "ow": "aʊ", "oi": "ɔɪ",
    "oy": "ɔɪ", "ai": "eɪ", "ay": "eɪ", "au": "ɔ", "aw": "ɔ", "oa": "oʊ",
    "ue": "u", "ew": "ju", "ei": "eɪ", "ey": "eɪ", "ie": "aɪ", "ui": "u",
}
R_COLOURED = {"ar": "ɑɹ", "or": "ɔɹ", "er": "ɝ", "ir": "ɝ", "ur": "ɝ", "yr": "ɝ"}
SPLIT = {"kw": ["k", "w"], "ks": ["k", "s"], "sk": ["s", "k"]}
SHORT = {"a": "æ", "e": "ɛ", "i": "ɪ", "o": "ɑ", "u": "ʌ", "y": "ɪ"}
LONG = {"a": "eɪ", "e": "i", "i": "aɪ", "o": "oʊ", "u": "ju", "y": "aɪ"}
FINAL = {"a": "ə", "e": "i", "i": "i", "o": "oʊ", "u": "u", "y": "i"}


def _is_vowel_at(word, i):
    if i < 0 or i >= len(word):
        return False
    ch = word[i]
    if ch == "y":  # consonant word-initially, or between a vowel and a vowel
        if i == 0:
            return False
        before_v = word[i - 1] in "aeiou"
        after_v = i + 1 < len(word) and word[i + 1] in "aeiou"
        return not (before_v and after_v)
    return ch in VOWELS


def transcribe(word):
    """List of (ipa, kind) segments, kind "V" (nucleus) or "C"."""
    w = word.lower()
    # Syllabic -le after a consonant (bottle, flimble): /.əl/
    if len(w) > 3 and w.endswith("le") and w[-3] not in "aeiouyl":
        return transcribe(w[:-2]) + [("ə", "V"), ("l", "C")]
    # Silent final e (magic e) when another vowel precedes it.
    magic_e = (len(w) >= 3 and w.endswith("e") and not _is_vowel_at(w, len(w) - 2)
               and any(_is_vowel_at(w, j) for j in range(len(w) - 2)))
    body = w[:-1] if magic_e else w
    out, i = [], 0
    while i < len(body):
        rest = body[i:]
        # Vowel digraphs and r-coloured vowels.
        if _is_vowel_at(body, i):
            matched = False
            for g in sorted(VOWEL_DIGRAPHS, key=len, reverse=True):
                if rest.startswith(g):
                    out.append((VOWEL_DIGRAPHS[g], "V")); i += len(g); matched = True
                    break
            if matched:
                continue
            if len(rest) >= 2 and rest[:2] in R_COLOURED and not _is_vowel_at(body, i + 2):
                out.append((R_COLOURED[rest[:2]], "V")); i += 2
                continue
            v = rest[0]
            at_end = i == len(body) - 1
            # Count consonant letters until the next vowel.
            j = i + 1
            while j < len(body) and not _is_vowel_at(body, j):
                j += 1
            n_cons = j - i - 1
            if at_end and not magic_e:
                out.append((FINAL[v], "V"))
            elif (magic_e and j == len(body) and n_cons == 1) or (n_cons == 1 and j < len(body)):
                out.append((LONG[v], "V"))  # magic e, or open syllable V.CV
            else:
                out.append((SHORT[v], "V"))
            i += 1
            continue
        # Consonants.
        for g in sorted(CONSONANT_GRAPHEMES, key=len, reverse=True):
            if rest.startswith(g):
                ipa = CONSONANT_GRAPHEMES[g]
                nxt = body[i + len(g)] if i + len(g) < len(body) else ("e" if magic_e and i + len(g) == len(body) else "")
                if g == "c":
                    ipa = "s" if nxt in ("e", "i", "y") else "k"
                elif g == "g":
                    ipa = "dʒ" if nxt in ("e", "i", "y") else "g"
                elif g == "gh":
                    ipa = "g" if i == 0 else ""
                elif g == "x":
                    ipa = "z" if i == 0 else "ks"
                elif g in ("h", "w") and not _is_vowel_at(body, i + 1) and i > 0:
                    ipa = ""  # post-vocalic h/w are silent (yeah, john)
                elif g == "n" and (nxt in ("k", "g", "q", "x") or (nxt == "c" and body[i + 2:i + 3] not in ("h", "e", "i", "y"))):
                    ipa = "ŋ"
                # Collapse doubled consonants (ll, tt, ...).
                if ipa and out and out[-1][0] == ipa:
                    ipa = ""
                if ipa:
                    for seg in SPLIT.get(ipa, [ipa]):
                        out.append((seg, "C"))
                i += len(g)
                break
        else:
            if rest[0] == "y":
                out.append(("j", "C"))
            i += 1
    return out


def to_ipa(word):
    segs = transcribe(word)
    ipa = "".join(s for s, _ in segs)
    if sum(1 for _, k in segs if k == "V") > 1:
        ipa = "ˈ" + ipa  # crude: stress on the first syllable
    return "/" + ipa + "/"


def syllable_count(word):
    w = word.lower()
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups)
    if w.endswith("e") and n > 1 and not w.endswith(("le", "ee", "ye")):
        n -= 1
    return max(n, 1)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    for w in sys.argv[1:] or ["glorp", "flimbo", "snarf", "blake", "chime", "quorvel", "zinthe"]:
        print(w, to_ipa(w), syllable_count(w))
