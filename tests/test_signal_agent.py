from __future__ import annotations

import unittest

from Agents.signal_agent import SignalAgent


class _Article:
    def __init__(
        self,
        sentiment: str,
        impact_level: str,
        relevance_confidence: float,
        actionability: float,
        relevance_score: float,
    ):
        self.sentiment = sentiment
        self.impact_level = impact_level
        self.relevance_confidence = relevance_confidence
        self.actionability = actionability
        self.relevance_score = relevance_score


class SignalAgentTests(unittest.TestCase):
    def test_positive_maps_to_bullish(self) -> None:
        agent = SignalAgent()
        article = _Article(
            sentiment="positive",
            impact_level="high",
            relevance_confidence=0.8,
            actionability=0.7,
            relevance_score=4.0,
        )
        result = agent.analyze(article)
        self.assertEqual(result["signal"], "bullish")
        self.assertGreater(result["strength"], 0.0)

    def test_strength_is_clamped(self) -> None:
        agent = SignalAgent()
        article = _Article(
            sentiment="negative",
            impact_level="high",
            relevance_confidence=10.0,
            actionability=10.0,
            relevance_score=50.0,
        )
        result = agent.analyze(article)
        self.assertEqual(result["signal"], "bearish")
        self.assertLessEqual(result["strength"], 1.0)


if __name__ == "__main__":
    unittest.main()
