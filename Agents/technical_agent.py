from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any

try:
    import yfinance as yf
except Exception:  # pragma: no cover - runtime dependency handling
    yf = None


LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class TechnicalIndicators:
    rsi_14: float | None = None
    ma_50: float | None = None
    latest_close: float | None = None
    trend_direction: str = "neutral"

    def to_dict(self) -> dict[str, Any]:
        return {
            "rsi_14": self.rsi_14,
            "ma_50": self.ma_50,
            "latest_close": self.latest_close,
            "trend_direction": self.trend_direction,
        }


class TechnicalAgent:
    """
    Technical analysis agent for directional signal generation.
    """

    def analyze(self, ticker: str) -> dict:
        ticker = ticker.strip().upper()
        if not ticker:
            return self._neutral_response("Ticker is empty.", TechnicalIndicators())

        if yf is None:
            return self._neutral_response("yfinance is not installed.", TechnicalIndicators())

        try:
            stock = yf.Ticker(ticker)
            history = stock.history(period="3mo", interval="1d", auto_adjust=False)
        except Exception as exc:
            LOGGER.warning("Technical fetch failed ticker=%s error=%s", ticker, exc)
            return self._neutral_response(
                f"Failed to fetch technical data: {exc}",
                TechnicalIndicators(),
            )

        if history is None or history.empty or "Close" not in history.columns:
            return self._neutral_response("No usable price history found.", TechnicalIndicators())

        close_series = history["Close"].dropna()
        if close_series.empty:
            return self._neutral_response("Close prices are unavailable.", TechnicalIndicators())

        rsi_14 = self._compute_rsi(close_series, period=14)
        ma_50 = self._compute_ma(close_series, window=50)
        latest_close = float(close_series.iloc[-1])

        trend_direction = "neutral"
        if ma_50 is not None:
            if latest_close > ma_50:
                trend_direction = "uptrend"
            elif latest_close < ma_50:
                trend_direction = "downtrend"

        indicators = TechnicalIndicators(
            rsi_14=rsi_14,
            ma_50=ma_50,
            latest_close=latest_close,
            trend_direction=trend_direction,
        )

        signal, strength, reason = self._signal_from_indicators(indicators)
        return {
            "signal": signal,
            "strength": strength,
            "indicators": indicators.to_dict(),
            "reason": reason,
        }

    def _signal_from_indicators(
        self, indicators: TechnicalIndicators
    ) -> tuple[str, float, str]:
        score = 0.0
        reasons: list[str] = []

        rsi = indicators.rsi_14
        if rsi is not None:
            if rsi > 70:
                score -= 1.0
                reasons.append("RSI above 70 indicates overbought conditions")
            elif rsi < 30:
                score += 1.0
                reasons.append("RSI below 30 indicates oversold conditions")
            else:
                reasons.append("RSI in neutral zone")

        if indicators.trend_direction == "uptrend":
            score += 0.8
            reasons.append("price above 50-day moving average")
        elif indicators.trend_direction == "downtrend":
            score -= 0.8
            reasons.append("price below 50-day moving average")
        else:
            reasons.append("trend is neutral versus 50-day moving average")

        if score >= 0.8:
            signal = "bullish"
        elif score <= -0.8:
            signal = "bearish"
        else:
            signal = "neutral"

        strength = min(1.0, max(0.0, abs(score) / 2.0))
        reason = "; ".join(reasons[:4]) if reasons else "Insufficient technical signals."
        return signal, round(strength, 4), reason

    @staticmethod
    def _compute_ma(close_series, window: int) -> float | None:
        try:
            if len(close_series) < window:
                return None
            return float(close_series.rolling(window=window).mean().iloc[-1])
        except Exception:
            return None

    @staticmethod
    def _compute_rsi(close_series, period: int = 14) -> float | None:
        try:
            if len(close_series) < period + 1:
                return None
            delta = close_series.diff()
            gain = delta.where(delta > 0, 0.0)
            loss = -delta.where(delta < 0, 0.0)
            avg_gain = gain.rolling(window=period, min_periods=period).mean()
            avg_loss = loss.rolling(window=period, min_periods=period).mean()
            latest_avg_gain = float(avg_gain.iloc[-1])
            latest_avg_loss = float(avg_loss.iloc[-1])
            if latest_avg_loss == 0:
                return 100.0
            rs = latest_avg_gain / latest_avg_loss
            rsi = 100 - (100 / (1 + rs))
            return float(rsi)
        except Exception:
            return None

    @staticmethod
    def _neutral_response(reason: str, indicators: TechnicalIndicators) -> dict:
        return {
            "signal": "neutral",
            "strength": 0.0,
            "indicators": indicators.to_dict(),
            "reason": reason,
        }
