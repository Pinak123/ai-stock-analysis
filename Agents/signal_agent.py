from __future__ import annotations


IMPACT_WEIGHT = {
    "high": 1.0,
    "medium": 0.7,
    "low": 0.4,
}


class SignalAgent:
    def analyze(self, article) -> dict:
        sentiment = (getattr(article, "sentiment", "neutral") or "neutral").lower()
        if sentiment == "positive":
            signal = "bullish"
        elif sentiment == "negative":
            signal = "bearish"
        else:
            signal = "neutral"

        impact_level = (getattr(article, "impact_level", "low") or "low").lower()
        impact_w = IMPACT_WEIGHT.get(impact_level, 0.4)
        relevance_confidence = float(getattr(article, "relevance_confidence", 0.0) or 0.0)
        actionability = float(getattr(article, "actionability", 0.0) or 0.0)
        relevance_score = float(getattr(article, "relevance_score", 0.0) or 0.0)

        strength = (
            impact_w * 0.4
            + relevance_confidence * 0.3
            + actionability * 0.2
            + (relevance_score / 5.0) * 0.1
        )
        strength = max(0.0, min(1.0, strength))

        reason = (
            f"Signal={signal} from sentiment={sentiment}, "
            f"impact_level={impact_level}, "
            f"confidence={relevance_confidence:.2f}, "
            f"actionability={actionability:.2f}, "
            f"relevance_score={relevance_score:.2f}"
        )
        return {
            "signal": signal,
            "strength": strength,
            "reason": reason,
        }
