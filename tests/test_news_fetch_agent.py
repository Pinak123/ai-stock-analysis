from __future__ import annotations

from datetime import datetime, timezone
import unittest

from Agents.news_fetch_agent import (
    FeedDiagnostics,
    NewsFetchRequest,
    TickerNewsAgent,
)


def _rss_item(title: str, link: str, description: str = "") -> dict:
    return {
        "title": title,
        "link": link,
        "description": description,
        "pubDate": datetime.now(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S +0000"),
        "source": "TestSource",
    }


class _FakeFetcher:
    def __init__(self, responses: dict[str, tuple[list[dict], FeedDiagnostics]]) -> None:
        self.responses = responses

    def fetch_rss_items(self, feed_url: str) -> tuple[list[dict], FeedDiagnostics]:
        if feed_url in self.responses:
            return self.responses[feed_url]
        return [], FeedDiagnostics(
            feed_url=feed_url,
            success=True,
            item_count=0,
        )


class CollectionPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.agent = TickerNewsAgent()

    def test_collection_keeps_raw_even_with_strict_rank_filter(self) -> None:
        feed_url = "https://example.com/feed"
        items = [_rss_item("HDFC Bank opens new branch", "https://example.com/1", "branch update")]
        self.agent.fetcher = _FakeFetcher(
            {
                feed_url: (
                    items,
                    FeedDiagnostics(feed_url=feed_url, success=True, item_count=len(items)),
                )
            }
        )
        self.agent._ticker_feed_urls = lambda *_args, **_kwargs: [feed_url]  # type: ignore[method-assign]
        self.agent._fetch_market_context = lambda **_kwargs: []  # type: ignore[method-assign]

        request = NewsFetchRequest(
            tickers=["HDFCBANK.NS"],
            include_market_news=False,
            keep_low_relevance_articles=False,
            min_relevance_score=10.0,
        )
        output = self.agent.run(request)
        ticker_output = output.ticker_news["HDFCBANK.NS"]

        self.assertGreater(len(ticker_output.raw_articles), 0)
        self.assertEqual(len(ticker_output.ranked_articles), 0)

    def test_company_title_without_finance_keyword_is_collected(self) -> None:
        feed_url = "https://example.com/feed2"
        items = [_rss_item("Reliance Industries launches new initiative", "https://example.com/2")]
        self.agent.fetcher = _FakeFetcher(
            {
                feed_url: (
                    items,
                    FeedDiagnostics(feed_url=feed_url, success=True, item_count=len(items)),
                )
            }
        )
        self.agent._ticker_feed_urls = lambda *_args, **_kwargs: [feed_url]  # type: ignore[method-assign]
        self.agent._fetch_market_context = lambda **_kwargs: []  # type: ignore[method-assign]

        request = NewsFetchRequest(tickers=["RELIANCE.NS"], include_market_news=False)
        output = self.agent.run(request)
        self.assertGreater(len(output.ticker_news["RELIANCE.NS"].raw_articles), 0)
        first = output.ticker_news["RELIANCE.NS"].raw_articles[0]
        self.assertIn(first.signal, {"bullish", "bearish", "neutral"})
        self.assertGreaterEqual(first.signal_strength, 0.0)

    def test_finance_keyword_with_weak_company_match_is_collected(self) -> None:
        feed_url = "https://example.com/feed3"
        items = [_rss_item("Quarter profit jumps after strong demand", "https://example.com/3")]
        self.agent.fetcher = _FakeFetcher(
            {
                feed_url: (
                    items,
                    FeedDiagnostics(feed_url=feed_url, success=True, item_count=len(items)),
                )
            }
        )
        self.agent._ticker_feed_urls = lambda *_args, **_kwargs: [feed_url]  # type: ignore[method-assign]
        self.agent._fetch_market_context = lambda **_kwargs: []  # type: ignore[method-assign]

        request = NewsFetchRequest(tickers=["INFY.NS"], include_market_news=False)
        output = self.agent.run(request)
        self.assertGreater(len(output.ticker_news["INFY.NS"].raw_articles), 0)

    def test_one_feed_403_does_not_abort_pipeline(self) -> None:
        bad_url = "https://example.com/forbidden"
        good_url = "https://example.com/good"
        items = [_rss_item("Infosys reports quarterly growth", "https://example.com/4")]
        self.agent.fetcher = _FakeFetcher(
            {
                bad_url: (
                    [],
                    FeedDiagnostics(
                        feed_url=bad_url,
                        success=False,
                        error_stage="network",
                        error_message="HTTP Error 403: Forbidden",
                    ),
                ),
                good_url: (
                    items,
                    FeedDiagnostics(feed_url=good_url, success=True, item_count=len(items)),
                ),
            }
        )
        self.agent._ticker_feed_urls = lambda *_args, **_kwargs: [bad_url, good_url]  # type: ignore[method-assign]
        self.agent._fetch_market_context = lambda **_kwargs: []  # type: ignore[method-assign]

        request = NewsFetchRequest(tickers=["INFY.NS"], include_market_news=False)
        output = self.agent.run(request)
        self.assertGreater(len(output.ticker_news["INFY.NS"].raw_articles), 0)
        self.assertTrue(any(not d.success and d.feed_url == bad_url for d in output.diagnostics))

    def test_google_items_collected_when_direct_rss_fails(self) -> None:
        direct_url = "https://example.com/direct-rss"
        google_url = "https://example.com/google-rss"
        items = [_rss_item("TCS wins major enterprise contract", "https://example.com/5")]
        self.agent.fetcher = _FakeFetcher(
            {
                direct_url: (
                    [],
                    FeedDiagnostics(
                        feed_url=direct_url,
                        success=False,
                        error_stage="network",
                        error_message="HTTP Error 403: Forbidden",
                    ),
                ),
                google_url: (
                    items,
                    FeedDiagnostics(feed_url=google_url, success=True, item_count=len(items)),
                ),
            }
        )
        self.agent._ticker_feed_urls = lambda *_args, **_kwargs: [direct_url, google_url]  # type: ignore[method-assign]
        self.agent._fetch_market_context = lambda **_kwargs: []  # type: ignore[method-assign]

        request = NewsFetchRequest(tickers=["TCS.NS"], include_market_news=False)
        output = self.agent.run(request)
        self.assertGreater(len(output.ticker_news["TCS.NS"].raw_articles), 0)
        self.assertGreater(len(output.ticker_news["TCS.NS"].ranked_articles), 0)

    def test_llm_relevance_is_limited_per_ticker(self) -> None:
        feed_url = "https://example.com/llm-feed"
        items = [
            _rss_item("Infosys quarterly results beat estimates", "https://example.com/6"),
            _rss_item("Infosys launches platform update", "https://example.com/7"),
            _rss_item("Infosys announces management changes", "https://example.com/8"),
        ]
        self.agent.fetcher = _FakeFetcher(
            {
                feed_url: (
                    items,
                    FeedDiagnostics(feed_url=feed_url, success=True, item_count=len(items)),
                )
            }
        )
        self.agent._ticker_feed_urls = lambda *_args, **_kwargs: [feed_url]  # type: ignore[method-assign]
        self.agent._fetch_market_context = lambda **_kwargs: []  # type: ignore[method-assign]

        class _FakeRelevanceAgent:
            def __init__(self) -> None:
                self.calls = 0

            def analyze(self, article, ticker: str) -> dict:
                self.calls += 1
                return {
                    "is_relevant": True,
                    "impact_level": "medium",
                    "impact_type": "other",
                    "confidence": 0.7,
                    "reason": f"Stubbed LLM for {ticker}",
                }

        fake_relevance = _FakeRelevanceAgent()
        self.agent.relevance_agent = fake_relevance

        request = NewsFetchRequest(
            tickers=["INFY.NS"],
            include_market_news=False,
            use_llm_relevance=True,
            max_llm_articles_per_ticker=2,
        )
        output = self.agent.run(request)
        ticker_output = output.ticker_news["INFY.NS"]

        self.assertEqual(fake_relevance.calls, 2)
        self.assertEqual(ticker_output.llm_relevance_processed, 2)


if __name__ == "__main__":
    unittest.main()
