"""Rank invented strings by English spelling-pattern likelihood.
Install: pip install cmudict
Run: python pronounceability.py zab xqz --length 3
"""
import argparse, math, itertools, re
from collections import Counter
import cmudict
WORDS = {w.lower() for w in cmudict.words() if re.fullmatch('[a-z]+', w.lower())}
counts = Counter()
contexts = Counter()
for word in WORDS:
    padded = '^^' + word + '$'
    for i in range(2, len(padded)):
        counts[padded[i-2:i+1]] += 1
        contexts[padded[i-2:i]] += 1

def likelihood(word):
    padded = '^^' + word + '$'
    return sum(math.log((counts[padded[i-2:i+1]] + 0.1) / (contexts[padded[i-2:i]] + 2.7)) for i in range(2, len(padded))) / (len(word)+1)

def eligible(word):
    return bool(re.fullmatch('[a-z]+', word)) and word not in WORDS

def rank(length=3):
    if not 1 <= length <= 4:
        raise ValueError('Exhaustive ranking supports lengths 1–4')
    candidates = (''.join(chars) for chars in itertools.product('abcdefghijklmnopqrstuvwxyz', repeat=length))
    return sorted(((likelihood(w),w) for w in candidates if eligible(w)), reverse=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('words', nargs='*')
    parser.add_argument('--length', type=int, default=3)
    parser.add_argument('--top', type=int, default=20)
    args = parser.parse_args()
    for word in args.words:
        word = word.lower()
        print(word, 'eligible' if eligible(word) else 'excluded', round(likelihood(word), 3))
    print('Top eligible candidates (higher log likelihood is better):')
    for value, word in rank(args.length)[:args.top]:
        print(word, round(value, 3))
