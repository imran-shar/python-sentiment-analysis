#!/usr/bin/env python3
"""Sentiment Analysis — Day 15 of the Daily AI & CS Mini Projects series.

Classify a sentence as positive, negative or neutral using a
lexicon-based approach — no machine-learning library, no API key, no
download. Pure Python standard library, so it runs anywhere.

How it works:
  1. The text is split into words (lower-cased, punctuation stripped).
  2. Each word is looked up in a positive / negative word list.
  3. A negator ("not", "never", ...) just before a sentiment word
     flips it ("not good" counts as negative).
  4. An intensifier ("very", "extremely", ...) just before a sentiment
     word makes it count more ("very happy" > "happy").

Run it:

    python sentiment.py "I love this movie, it was amazing!"
    python sentiment.py --file reviews.txt
    python sentiment.py --demo
"""

import argparse
import re
import sys

# ---------------------------------------------------------------------------
# Lexicons — small on purpose; the point is the pipeline, not a huge corpus.
# ---------------------------------------------------------------------------
POSITIVE_WORDS = {
    "love", "loved", "loves", "amazing", "great", "excellent", "fantastic",
    "wonderful", "awesome", "brilliant", "perfect", "best", "good", "nice",
    "happy", "joy", "joyful", "delighted", "pleased", "glad", "excited",
    "beautiful", "gorgeous", "impressive", "outstanding", "superb",
    "enjoy", "enjoyed", "enjoyable", "fun", "funny", "hilarious", "helpful",
    "easy", "fast", "smooth", "clean", "fresh", "tasty", "delicious",
    "comfortable", "friendly", "kind", "smart", "clever", "strong",
    "success", "successful", "win", "winner", "recommend", "recommended",
    "like", "liked", "likes", "love", "lovely", "sweet", "cool", "super",
    "incredible", "remarkable", "fabulous", "terrific", "marvellous",
    "satisfied", "satisfying", "worth", "valuable", "useful", "brilliant",
}

NEGATIVE_WORDS = {
    "hate", "hated", "hates", "terrible", "awful", "horrible", "bad",
    "worst", "poor", "sad", "angry", "annoyed", "frustrated", "disappointed",
    "disappointing", "boring", "dull", "ugly", "slow", "broken", "useless",
    "waste", "wasted", "wrong", "fail", "failed", "failure", "disaster",
    "annoying", "rude", "dirty", "stale", "cold", "expensive", "overpriced",
    "difficult", "hard", "confusing", "messy", "noisy", "uncomfortable",
    "unfriendly", "mean", "stupid", "weak", "problem", "problems",
    "complaint", "refund", "scam", "fake", "lie", "lies", "cheat",
    "dislike", "disliked", "dislikes", "regret", "regretted", "sorry",
    "painful", "hurt", "hurts", "sucks", "sucked", "awful", "dreadful",
    "pathetic", "ridiculous", "absurd", "pointless", "worthless",
}

# Words that flip the next sentiment word ("not good" = negative).
NEGATORS = {"not", "no", "never", "none", "nobody", "nothing", "neither",
            "nor", "cannot", "can't", "don't", "doesn't", "didn't", "won't",
            "wouldn't", "isn't", "aren't", "wasn't", "weren't", "hardly",
            "barely", "seldom"}

# Words that scale the next sentiment word ("very happy" > "happy").
INTENSIFIERS = {
    "very": 1.5, "really": 1.5, "so": 1.5, "totally": 1.5, "absolutely": 2.0,
    "extremely": 2.0, "incredibly": 2.0, "highly": 1.5, "quite": 1.25,
    "pretty": 1.25, "rather": 1.25, "slightly": 0.5, "a": 1.0, "bit": 0.5,
    "somewhat": 0.75, "super": 1.75, "amazingly": 2.0,
}

TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
NEUTRAL_THRESHOLD = 0.2


# ---------------------------------------------------------------------------
# Core logic (pure functions — easy to test without touching the disk)
# ---------------------------------------------------------------------------

def tokenize(text):
    """Split text into lower-case words, dropping punctuation."""
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    return TOKEN_RE.findall(text.lower())


def score_word(word, previous_words):
    """Score one word: +weight for positive, -weight for negative.

    `previous_words` are the words just before it (for negation and
    intensifiers). Returns 0 for words that carry no sentiment.
    """
    if word in POSITIVE_WORDS:
        weight = 1.0
        sign = 1
    elif word in NEGATIVE_WORDS:
        weight = 1.0
        sign = -1
    else:
        return 0.0
    # Negator in the last 2 words flips the sign ("not good", "never liked").
    for prev in previous_words[-2:]:
        if prev in NEGATORS:
            sign = -sign
            break
    # Intensifier directly before scales the weight ("very happy").
    if previous_words and previous_words[-1] in INTENSIFIERS:
        weight *= INTENSIFIERS[previous_words[-1]]
    return sign * weight


def analyze(text):
    """Analyse one piece of text.

    Returns a dict: sentiment label, score (-1.0 .. 1.0), the positive
    and negative words found, and the raw counts.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    tokens = tokenize(text)
    positive, negative = [], []
    total = 0.0
    for i, word in enumerate(tokens):
        s = score_word(word, tokens[max(0, i - 2):i])
        if s > 0:
            positive.append(word)
        elif s < 0:
            negative.append(word)
        total += s
    hits = len(positive) + len(negative)
    score = total / hits if hits else 0.0
    score = max(-1.0, min(1.0, score))
    if score >= NEUTRAL_THRESHOLD:
        sentiment = "positive"
    elif score <= -NEUTRAL_THRESHOLD:
        sentiment = "negative"
    else:
        sentiment = "neutral"
    return {
        "text": text,
        "sentiment": sentiment,
        "score": round(score, 3),
        "positive_words": positive,
        "negative_words": negative,
        "positive_count": len(positive),
        "negative_count": len(negative),
    }


def classify(text):
    """Return just the sentiment label: positive, negative or neutral."""
    return analyze(text)["sentiment"]


def analyze_batch(texts):
    """Analyse a list of texts; returns a list of result dicts."""
    return [analyze(t) for t in texts]


def summarize(results):
    """Summarise a batch: counts per label and the average score."""
    counts = {"positive": 0, "negative": 0, "neutral": 0}
    for r in results:
        counts[r["sentiment"]] += 1
    average = (
        round(sum(r["score"] for r in results) / len(results), 3)
        if results else 0.0
    )
    return {"total": len(results), "counts": counts, "average_score": average}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

DEMO_TEXTS = [
    "I love this movie, it was absolutely amazing!",
    "The food was terrible and the service was rude.",
    "The meeting is at 3pm in room 5.",
    "Not bad at all, I really enjoyed it.",
    "Very disappointing — slow, expensive and broken.",
    "What a wonderful day with my family!",
    "I hate waiting in long queues.",
    "The package arrived on time.",
]


def format_result(result):
    label = result["sentiment"].upper()
    score = result["score"]
    line = f"[{label} {score:+.2f}] {result['text']}"
    details = []
    if result["positive_words"]:
        details.append("+" + ", ".join(result["positive_words"]))
    if result["negative_words"]:
        details.append("-" + ", ".join(result["negative_words"]))
    if details:
        line += "  (" + "; ".join(details) + ")"
    return line


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Sentiment Analysis — positive, negative or neutral."
    )
    parser.add_argument("text", nargs="?", help="Text to analyse.")
    parser.add_argument("--file", help="File with one text per line.")
    parser.add_argument("--demo", action="store_true",
                        help="Analyse a few built-in example sentences.")
    args = parser.parse_args(argv)

    texts = []
    if args.demo:
        texts = DEMO_TEXTS
    elif args.file:
        try:
            with open(args.file, encoding="utf-8") as f:
                texts = [line.strip() for line in f if line.strip()]
        except OSError as exc:
            print(f"Error: cannot read {args.file}: {exc}", file=sys.stderr)
            return 1
    elif args.text:
        texts = [args.text]
    else:
        parser.print_help()
        return 0

    results = analyze_batch(texts)
    for result in results:
        print(format_result(result))
    if len(results) > 1:
        s = summarize(results)
        print()
        print(f"Total: {s['total']} | "
              f"positive: {s['counts']['positive']} | "
              f"negative: {s['counts']['negative']} | "
              f"neutral: {s['counts']['neutral']} | "
              f"average score: {s['average_score']:+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
