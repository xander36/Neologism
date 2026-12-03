"""Phonotactic well-formedness: does the word's (approximate) IPA form obey
English onset / nucleus / coda constraints?

Syllabification uses the Maximal Onset Principle: each medial consonant
cluster is split so the following onset is as long as possible while
still a legal word-initial onset, and the remainder must be a legal coda.
"""
from ipa import transcribe

C = {"p", "b", "t", "d", "k", "g", "f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "h",
     "tʃ", "dʒ", "m", "n", "ŋ", "l", "ɹ", "w", "j"}

# Legal English onsets (General American).
ONSETS = {()} | {(c,) for c in C - {"ŋ", "ʒ"}} | {tuple(o.split()) for o in """
    p l|b l|k l|g l|f l|s l|p ɹ|b ɹ|t ɹ|d ɹ|k ɹ|g ɹ|f ɹ|θ ɹ|ʃ ɹ|
    t w|d w|k w|g w|s w|θ w|p j|b j|k j|g j|m j|f j|v j|h j|n j|l j|
    s p|s t|s k|s m|s n|s f|
    s p l|s p ɹ|s t ɹ|s k ɹ|s k w|s k l|s p j|s k j|s t j""".replace("\n", "").split("|")}

# Core codas; a word-final coda may add up to two coronal "appendix"
# obstruents (s z t d θ), as in next, sixths, text.
CORE_CODAS = {()} | {(c,) for c in C - {"h", "w", "j"}} | {tuple(o.split()) for o in """
    l p|l b|l t|l d|l k|l f|l v|l θ|l s|l z|l ʃ|l tʃ|l dʒ|l m|l n|
    ɹ p|ɹ b|ɹ t|ɹ d|ɹ k|ɹ g|ɹ f|ɹ v|ɹ θ|ɹ s|ɹ z|ɹ ʃ|ɹ tʃ|ɹ dʒ|ɹ m|ɹ n|ɹ l|
    m p|m f|n t|n d|n tʃ|n dʒ|n s|n z|n θ|ŋ k|
    s p|s t|s k|f t|p t|k t|k s|p s|t s|d z|b z|g z|f θ|ʃ t|θ s""".replace("\n", "").split("|")}
APPENDIX = {"s", "z", "t", "d", "θ"}


def legal_coda(cluster, final):
    cl = tuple(cluster)
    if cl in CORE_CODAS:
        return True
    if final:
        for k in (1, 2):
            if len(cl) > k and all(c in APPENDIX for c in cl[-k:]) and cl[:-k] in CORE_CODAS:
                return True
    return False


def syllabify(word):
    """Return (syllables, problems). Each syllable is (onset, nucleus, coda)."""
    segs = transcribe(word)
    problems = []
    nuclei = [i for i, (_, k) in enumerate(segs) if k == "V"]
    if not nuclei:
        return [], ["no vowel nucleus"]
    phon = [s for s, _ in segs]

    # Clusters: before the first nucleus, between nuclei, after the last.
    first, last = nuclei[0], nuclei[-1]
    onset0 = tuple(phon[:first])
    if onset0 not in ONSETS:
        problems.append(f"illegal onset /{''.join(onset0)}/")
    sylls = []
    onset = onset0
    for a, b in zip(nuclei, nuclei[1:]):
        cluster = phon[a + 1:b]
        split = None
        for cut in range(0, len(cluster) + 1):  # cut=0 is the longest onset
            if tuple(cluster[cut:]) in ONSETS and legal_coda(cluster[:cut], final=False):
                split = cut
                break
        if split is None:
            problems.append(f"illegal medial cluster /{''.join(cluster)}/")
            split = len(cluster)
        sylls.append((onset, phon[a], tuple(cluster[:split])))
        onset = tuple(cluster[split:])
    coda = tuple(phon[last + 1:])
    if not legal_coda(coda, final=True):
        problems.append(f"illegal coda /{''.join(coda)}/")
    sylls.append((onset, phon[last], coda))
    return sylls, problems


def syllabified_ipa(word):
    sylls, _ = syllabify(word)
    parts = ["".join(o) + n + "".join(c) for o, n, c in sylls]
    return "/" + ("ˈ" if len(parts) > 1 else "") + ".".join(parts) + "/"


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    for w in sys.argv[1:] or ["glorp", "flimbo", "quorvel", "zinthe", "ngoop", "tlick",
                              "blorft", "snarkt", "mupkla", "vrask", "trelkin"]:
        sylls, probs = syllabify(w)
        print(f"{w:9s} {syllabified_ipa(w):16s} {'OK' if not probs else '; '.join(probs)}")
