# Sentiment Analysis — Day 15

Classify a sentence as **positive**, **negative** or **neutral** using a
lexicon-based approach — word lists, negation handling and intensifiers.
No machine-learning library, no API key, no download: pure Python
standard library, runs anywhere.

## How to run

```bash
# Analyse one sentence
python sentiment.py "I love this movie, it was amazing!"

# Analyse a file (one text per line)
python sentiment.py --file reviews.txt

# Try the built-in examples
python sentiment.py --demo
```

Example output:

```
[POSITIVE +1.00] I love this movie, it was amazing!  (+love, amazing)
[NEGATIVE -1.00] The food was terrible and the service was rude.  (-terrible, rude)
[NEUTRAL +0.00] The meeting is at 3pm in room 5.
```

## How it works

1. **Tokenize** — split the text into lower-case words, punctuation dropped.
2. **Look up** — each word is checked against a positive and a negative
   word list.
3. **Negation** — a negator ("not", "never", "don't", ...) just before a
   sentiment word flips it: "not good" counts as negative, "not bad"
   counts as positive.
4. **Intensifiers** — "very", "extremely", "absolutely" scale the next
   sentiment word up; "slightly" scales it down.
5. **Score** — the average of the (signed, weighted) sentiment words,
   from -1.0 to +1.0. ≥ +0.2 is positive, ≤ -0.2 is negative, anything
   in between is neutral.

## Run the tests

```bash
python -m unittest test_sentiment -v
```

## What you learn

- **NLP preprocessing** — tokenization, lower-casing, punctuation
- **Lexicon-based sentiment** — the classic baseline before ML models
- **Negation handling** — why "not good" is not positive
- **Intensifiers** — how "very" and "slightly" change a score
- **Batch processing** — analyse many texts and summarise the counts

## Ideas to extend

- Train a Naive Bayes classifier on labelled reviews (like Day 14)
- Add a bigger lexicon, or load one from a file (e.g. AFINN, VADER)
- Handle emojis 🙂 🙁 as sentiment signals
- Plot the sentiment of a whole file over time
