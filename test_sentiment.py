#!/usr/bin/env python3
"""Tests for the Day 15 Sentiment Analysis (lexicon-based, stdlib only)."""

import subprocess
import sys
import unittest

from sentiment import (
    analyze,
    analyze_batch,
    classify,
    format_result,
    score_word,
    summarize,
    tokenize,
)


class TestTokenize(unittest.TestCase):
    def test_lowercases_and_strips_punctuation(self):
        self.assertEqual(
            tokenize("I LOVE this! Really, it's Great."),
            ["i", "love", "this", "really", "it's", "great"],
        )

    def test_empty_text(self):
        self.assertEqual(tokenize(""), [])

    def test_non_string_rejected(self):
        with self.assertRaises(ValueError):
            tokenize(123)


class TestClassify(unittest.TestCase):
    def test_clearly_positive(self):
        self.assertEqual(classify("I love this, it is amazing!"), "positive")
        self.assertEqual(classify("What a wonderful day!"), "positive")

    def test_clearly_negative(self):
        self.assertEqual(classify("I hate this, it is terrible."), "negative")
        self.assertEqual(classify("The worst experience ever."), "negative")

    def test_neutral_has_no_sentiment_words(self):
        self.assertEqual(classify("The meeting is at 3pm."), "neutral")
        self.assertEqual(classify("The package arrived on Tuesday."), "neutral")

    def test_empty_text_is_neutral(self):
        self.assertEqual(classify(""), "neutral")
        self.assertEqual(classify("   "), "neutral")

    def test_case_insensitive(self):
        self.assertEqual(classify("I LOVE THIS"), "positive")
        self.assertEqual(classify("THIS IS TERRIBLE"), "negative")


class TestNegation(unittest.TestCase):
    def test_not_good_is_negative(self):
        self.assertEqual(classify("This is not good."), "negative")

    def test_not_bad_is_positive(self):
        self.assertEqual(classify("Not bad at all."), "positive")

    def test_never_liked_flips(self):
        self.assertEqual(classify("I never liked it."), "negative")

    def test_score_word_flips_with_negator(self):
        self.assertLess(score_word("good", ["not"]), 0)
        self.assertGreater(score_word("bad", ["not"]), 0)


class TestIntensifiers(unittest.TestCase):
    def test_very_boosts_positive(self):
        # Mixed sentences keep the average off the +1.0 cap, so the
        # intensifier's boost is visible in the score.
        plain = analyze("happy and sad")["score"]
        boosted = analyze("very happy and sad")["score"]
        self.assertGreater(boosted, plain)

    def test_very_boosts_negative(self):
        plain = analyze("terrible and great")["score"]
        boosted = analyze("very terrible and great")["score"]
        self.assertLess(boosted, plain)

    def test_slightly_softens(self):
        # "slightly good" still positive but weaker than plain "good".
        self.assertLess(analyze("slightly good")["score"],
                        analyze("good")["score"])


class TestAnalyze(unittest.TestCase):
    def test_score_in_range(self):
        for text in ("I love it!", "I hate it!", "The cat sat."):
            score = analyze(text)["score"]
            self.assertGreaterEqual(score, -1.0)
            self.assertLessEqual(score, 1.0)

    def test_reports_found_words(self):
        result = analyze("I love the beautiful view but hate the slow service.")
        self.assertIn("love", result["positive_words"])
        self.assertIn("beautiful", result["positive_words"])
        self.assertIn("hate", result["negative_words"])
        self.assertIn("slow", result["negative_words"])
        self.assertEqual(result["positive_count"], 2)
        self.assertEqual(result["negative_count"], 2)

    def test_mixed_sentence_is_neutral(self):
        # One positive + one negative cancel out.
        self.assertEqual(
            analyze("I love the view but hate the service.")["sentiment"],
            "neutral",
        )


class TestBatchAndSummary(unittest.TestCase):
    def test_batch_returns_one_result_each(self):
        results = analyze_batch(["I love it!", "I hate it!", "Hello."])
        self.assertEqual(len(results), 3)
        self.assertEqual([r["sentiment"] for r in results],
                         ["positive", "negative", "neutral"])

    def test_summary_counts(self):
        results = analyze_batch(["I love it!", "I hate it!", "Hello.",
                                 "Amazing!", "Terrible!"])
        s = summarize(results)
        self.assertEqual(s["total"], 5)
        self.assertEqual(s["counts"]["positive"], 2)
        self.assertEqual(s["counts"]["negative"], 2)
        self.assertEqual(s["counts"]["neutral"], 1)

    def test_summary_of_empty_batch(self):
        self.assertEqual(summarize([]),
                         {"total": 0,
                          "counts": {"positive": 0, "negative": 0, "neutral": 0},
                          "average_score": 0.0})


class TestCLI(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "sentiment.py", *args],
            capture_output=True, text=True, timeout=30,
        )

    def test_cli_positive(self):
        result = self.run_cli("I love this movie!")
        self.assertEqual(result.returncode, 0)
        self.assertIn("POSITIVE", result.stdout)

    def test_cli_negative(self):
        result = self.run_cli("This is terrible.")
        self.assertEqual(result.returncode, 0)
        self.assertIn("NEGATIVE", result.stdout)

    def test_cli_demo(self):
        result = self.run_cli("--demo")
        self.assertEqual(result.returncode, 0)
        self.assertIn("POSITIVE", result.stdout)
        self.assertIn("NEGATIVE", result.stdout)
        self.assertIn("Total: 8", result.stdout)

    def test_cli_no_args_shows_help(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0)
        self.assertIn("usage:", result.stdout.lower())


if __name__ == "__main__":
    unittest.main()
