from __future__ import annotations

import unittest

from Agents.synthesis_agent import SynthesisAgent


class _Article:
    def __init__(
        self,
        signal: str,
        signal_strength: float,
        is_relevant: bool = True,
        relevance_confidence: float = 0.6,
    ):
        self.signal = signal
        self.signal_strength = signal_strength
        self.is_relevant = is_relevant
        self.relevance_confidence = relevance_confidence


class SynthesisAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.agent = SynthesisAgent()

    def test_strong_bullish_alignment_returns_buy(self) -> None:
        news = [_Article("bullish", 0.7), _Article("neutral", 0.4)]
        fundamental = {"signal": "bullish", "strength": 0.8}
        technical = {"signal": "bullish", "strength": 0.7}
        result = self.agent.analyze(news, fundamental, technical)
        self.assertEqual(result["final_signal"], "buy")
        self.assertEqual(result["signal_alignment"], "aligned")

    def test_strong_bearish_alignment_returns_sell(self) -> None:
        news = [_Article("bearish", 0.8)]
        fundamental = {"signal": "bearish", "strength": 0.8}
        technical = {"signal": "bearish", "strength": 0.6}
        result = self.agent.analyze(news, fundamental, technical)
        self.assertEqual(result["final_signal"], "sell")

    def test_conflicting_fundamental_vs_technical_returns_hold(self) -> None:
        news = [_Article("neutral", 0.5)]
        fundamental = {"signal": "bullish", "strength": 0.9}
        technical = {"signal": "bearish", "strength": 0.8}
        result = self.agent.analyze(news, fundamental, technical)
        self.assertEqual(result["final_signal"], "hold")
        self.assertEqual(result["signal_alignment"], "conflicting")

    def test_filtered_news_input_keeps_direction_consistent(self) -> None:
        # Pipeline now performs hard filtering before synthesis, so synthesis
        # receives an already filtered news set.
        news = [_Article("bullish", 0.6, is_relevant=True)]
        fundamental = {"signal": "neutral", "strength": 0.2}
        technical = {"signal": "neutral", "strength": 0.2}
        result = self.agent.analyze(news, fundamental, technical)
        self.assertEqual(result["components"]["news"]["direction"], "bullish")


if __name__ == "__main__":
    unittest.main()
