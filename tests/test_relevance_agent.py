from __future__ import annotations

import unittest

from Agents.relevance_agent import RelevanceAgent


class _Article:
    def __init__(self, title: str, summary: str):
        self.title = title
        self.summary = summary


class RelevanceAgentTests(unittest.TestCase):
    def test_parses_valid_json_response(self) -> None:
        def fake_llm(_prompt: str) -> str:
            return (
                '{"is_relevant": true, "impact_level": "high", '
                '"impact_type": "earnings", "confidence": 0.92, '
                '"reason": "Quarterly result changes valuation outlook."}'
            )

        agent = RelevanceAgent(fake_llm)
        result = agent.analyze(_Article("Reliance Q4 results", "Profit beats estimate"), "RELIANCE.NS")

        self.assertTrue(result["is_relevant"])
        self.assertEqual(result["impact_level"], "high")
        self.assertEqual(result["impact_type"], "earnings")
        self.assertGreaterEqual(result["confidence"], 0.9)
        self.assertTrue(result["reason"])

    def test_falls_back_on_bad_json(self) -> None:
        def fake_llm(_prompt: str) -> str:
            return "not-json-response"

        agent = RelevanceAgent(fake_llm)
        result = agent.analyze(_Article("Title", "Summary"), "INFY.NS")

        self.assertIn("is_relevant", result)
        self.assertEqual(result["impact_level"], "low")
        self.assertEqual(result["impact_type"], "other")
        self.assertEqual(result["confidence"], 0.0)


if __name__ == "__main__":
    unittest.main()
