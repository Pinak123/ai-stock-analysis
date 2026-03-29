import { useEffect, useMemo, useState } from "react";

const API_URL = "http://127.0.0.1:8000/analyze";
const WATCHLIST_URL = "http://127.0.0.1:8000/watchlist";

function toPercent(value) {
  const num = Number(value ?? 0);
  return `${Math.round(num * 100)}%`;
}

function decisionMeta(signal) {
  const normalized = String(signal ?? "").toLowerCase();
  if (normalized === "buy") return { label: "BUY", color: "text-emerald-600" };
  if (normalized === "sell") return { label: "SELL", color: "text-rose-600" };
  return { label: "HOLD", color: "text-amber-600" };
}

function App() {
  const [ticker, setTicker] = useState("TCS.NS");
  const [watchlist, setWatchlist] = useState([]);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  const finalDecision = result?.final_decision ?? {};
  const summary = finalDecision.summary ?? result?.summary ?? {};
  const factors = finalDecision.factors ?? { bullish: [], bearish: [], neutral: [] };
  const scores = finalDecision.scores ?? { news: 0, fundamental: 0, technical: 0 };
  const fundamental = result?.fundamental ?? {};
  const technical = result?.technical ?? {};
  const indicators = technical?.indicators ?? {};
  const metrics = fundamental?.metrics ?? {};
  const articles = result?.news ?? [];

  const decision = useMemo(
    () => decisionMeta(finalDecision.final_signal ?? finalDecision.signal ?? "hold"),
    [finalDecision]
  );

  useEffect(() => {
    fetchWatchlist();
  }, []);

  async function fetchWatchlist() {
    try {
      const response = await fetch(WATCHLIST_URL);
      if (!response.ok) return;
      const payload = await response.json();
      setWatchlist(payload.watchlist ?? []);
    } catch {
      // non-blocking for core analysis workflow
    }
  }

  async function addToWatchlist() {
    const cleanTicker = ticker.trim().toUpperCase();
    if (!cleanTicker) return;
    try {
      const response = await fetch(`${WATCHLIST_URL}/add`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ticker: cleanTicker }),
      });
      if (!response.ok) throw new Error("Could not add ticker.");
      const payload = await response.json();
      setWatchlist(payload.watchlist ?? []);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not add ticker.");
    }
  }

  async function removeFromWatchlist(itemTicker) {
    try {
      const response = await fetch(`${WATCHLIST_URL}/remove`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ticker: itemTicker }),
      });
      if (!response.ok) throw new Error("Could not remove ticker.");
      const payload = await response.json();
      setWatchlist(payload.watchlist ?? []);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not remove ticker.");
    }
  }

  async function handleAnalyze(nextTicker) {
    const cleanTicker = String(nextTicker ?? ticker).trim().toUpperCase();
    if (!cleanTicker) {
      setError("Please enter a valid ticker.");
      return;
    }

    setTicker(cleanTicker);
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const response = await fetch(API_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ticker: cleanTicker }),
      });

      if (!response.ok) {
        let message = `Request failed (${response.status})`;
        try {
          const payload = await response.json();
          message = payload?.detail?.message || payload?.detail?.error || message;
        } catch {
          // ignore parse failure and use default message
        }
        throw new Error(message);
      }

      const payload = await response.json();
      setResult(payload);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Something went wrong.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen bg-slate-100 text-slate-900">
      <div className="mx-auto max-w-6xl p-6">
        <header className="mb-6 rounded-2xl bg-white p-6 shadow-md">
          <h1 className="text-3xl font-bold">Financial AI Analyzer</h1>
          <p className="mt-2 text-sm text-slate-500">
            Multi-agent stock analysis powered by news, fundamentals, and technical signals.
          </p>
          <div className="mt-5 flex flex-col gap-3 sm:flex-row">
            <input
              value={ticker}
              onChange={(e) => setTicker(e.target.value.toUpperCase())}
              placeholder="Enter ticker e.g. TCS.NS"
              className="w-full rounded-xl border border-slate-300 bg-white px-4 py-3 text-sm outline-none ring-blue-200 transition focus:ring-2"
            />
            <button
              onClick={() => handleAnalyze()}
              disabled={loading}
              className="rounded-xl bg-blue-600 px-6 py-3 text-sm font-medium text-white shadow transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:bg-blue-300"
            >
              {loading ? "Analyzing..." : "Analyze"}
            </button>
            <button
              onClick={addToWatchlist}
              disabled={loading}
              className="rounded-xl bg-slate-700 px-6 py-3 text-sm font-medium text-white shadow transition hover:bg-slate-800 disabled:cursor-not-allowed disabled:bg-slate-400"
            >
              Add to Watchlist
            </button>
          </div>
          {error ? <p className="mt-3 text-sm text-rose-600">{error}</p> : null}
        </header>

        <section className="mb-6 rounded-2xl bg-white p-5 shadow-md">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-lg font-semibold">My Watchlist</h2>
            <span className="text-xs text-slate-500">{watchlist.length} stocks</span>
          </div>
          {watchlist.length ? (
            <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
              {watchlist.map((item) => {
                const active = ticker === item;
                return (
                  <div
                    key={item}
                    className={`flex items-center justify-between rounded-xl border px-3 py-2 ${
                      active
                        ? "border-blue-400 bg-blue-50"
                        : "border-slate-200 bg-slate-50"
                    }`}
                  >
                    <button
                      onClick={() => {
                        setTicker(item);
                        handleAnalyze(item);
                      }}
                      className="text-sm font-medium text-slate-800 hover:text-blue-700"
                    >
                      {item}
                    </button>
                    <div className="flex items-center gap-1">
                      <button
                        onClick={() => handleAnalyze(item)}
                        className="rounded-md bg-blue-600 px-2 py-1 text-xs text-white hover:bg-blue-700"
                      >
                        Analyze
                      </button>
                      <button
                        onClick={() => removeFromWatchlist(item)}
                        className="rounded-md bg-rose-100 px-2 py-1 text-xs text-rose-700 hover:bg-rose-200"
                      >
                        Remove
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          ) : (
            <p className="text-sm text-slate-400">No stocks saved yet.</p>
          )}
        </section>

        {loading ? (
          <div className="mb-6 rounded-2xl bg-white p-10 text-center shadow-md">
            <div className="mx-auto h-9 w-9 animate-spin rounded-full border-4 border-slate-200 border-t-blue-600" />
            <p className="mt-3 text-sm text-slate-500">Running full multi-agent analysis...</p>
          </div>
        ) : null}

        {!loading && result ? (
          <div className="space-y-6">
            <section className="rounded-2xl bg-white p-6 shadow-md">
              <p className="text-xs uppercase tracking-widest text-slate-500">Summary</p>
              <div className="mt-2 flex flex-wrap items-center gap-3">
                <span className={`text-3xl font-bold ${decision.color}`}>{decision.label}</span>
                <span className="rounded-full bg-slate-100 px-3 py-1 text-sm text-slate-600">
                  Confidence: {toPercent(summary.confidence ?? finalDecision.confidence)}
                </span>
              </div>
              <p className="mt-3 text-sm text-slate-700">
                {summary.key_insight || finalDecision.reasoning || "No summary insight available."}
              </p>
            </section>

            <section className="grid gap-4 md:grid-cols-3">
              <div className="rounded-2xl bg-white p-5 shadow-md">
                <h2 className="font-semibold text-emerald-700">Bullish Factors</h2>
                <ul className="mt-3 list-disc space-y-1 pl-5 text-sm text-slate-700">
                  {(factors.bullish ?? []).length ? (
                    (factors.bullish ?? []).map((item, idx) => <li key={`b-${idx}`}>{item}</li>)
                  ) : (
                    <li className="list-none text-slate-400">No strong bullish factors.</li>
                  )}
                </ul>
              </div>
              <div className="rounded-2xl bg-white p-5 shadow-md">
                <h2 className="font-semibold text-rose-700">Bearish Factors</h2>
                <ul className="mt-3 list-disc space-y-1 pl-5 text-sm text-slate-700">
                  {(factors.bearish ?? []).length ? (
                    (factors.bearish ?? []).map((item, idx) => <li key={`br-${idx}`}>{item}</li>)
                  ) : (
                    <li className="list-none text-slate-400">No strong bearish factors.</li>
                  )}
                </ul>
              </div>
              <div className="rounded-2xl bg-white p-5 shadow-md">
                <h2 className="font-semibold text-slate-600">Neutral Factors</h2>
                <ul className="mt-3 list-disc space-y-1 pl-5 text-sm text-slate-700">
                  {(factors.neutral ?? []).length ? (
                    (factors.neutral ?? []).map((item, idx) => <li key={`n-${idx}`}>{item}</li>)
                  ) : (
                    <li className="list-none text-slate-400">No neutral factors listed.</li>
                  )}
                </ul>
              </div>
            </section>

            <section className="grid gap-4 md:grid-cols-2">
              <div className="rounded-2xl bg-white p-5 shadow-md">
                <h2 className="text-lg font-semibold">Fundamental Metrics</h2>
                <div className="mt-3 grid grid-cols-2 gap-3 text-sm">
                  <MetricItem label="PE Ratio" value={metrics.pe_ratio} />
                  <MetricItem label="Profit Margin" value={percentOrDash(metrics.profit_margin)} />
                  <MetricItem label="EPS" value={metrics.eps} />
                  <MetricItem
                    label="Revenue Growth"
                    value={percentOrDash(metrics.revenue_growth)}
                  />
                </div>
              </div>

              <div className="rounded-2xl bg-white p-5 shadow-md">
                <h2 className="text-lg font-semibold">Technical Metrics</h2>
                <div className="mt-3 grid grid-cols-2 gap-3 text-sm">
                  <MetricItem label="RSI" value={indicators.rsi_14} />
                  <MetricItem label="Trend" value={indicators.trend_direction || "-"} />
                  <MetricItem label="MA (50)" value={indicators.ma_50} />
                  <MetricItem label="Latest Close" value={indicators.latest_close} />
                </div>
              </div>
            </section>

            <section className="rounded-2xl bg-white p-5 shadow-md">
              <h2 className="text-lg font-semibold">Score Breakdown</h2>
              <div className="mt-3 grid gap-3 md:grid-cols-3">
                <ScoreItem label="News Score" value={scores.news} />
                <ScoreItem label="Fundamental Score" value={scores.fundamental} />
                <ScoreItem label="Technical Score" value={scores.technical} />
              </div>
            </section>

            <section className="rounded-2xl bg-white p-5 shadow-md">
              <h2 className="text-lg font-semibold">News Articles</h2>
              {articles.length ? (
                <div className="mt-3 space-y-3">
                  {articles.map((article, idx) => (
                    <article
                      key={`${article.url || article.title || "news"}-${idx}`}
                      className="rounded-xl border border-slate-200 bg-slate-50 p-4"
                    >
                      <div className="flex flex-wrap items-center gap-2">
                        <span
                          className={`rounded-full px-2 py-0.5 text-xs font-semibold ${signalBadge(
                            article.signal
                          )}`}
                        >
                          {(article.signal || "neutral").toUpperCase()}
                        </span>
                        <span className="text-xs text-slate-500">
                          Strength: {toPercent(article.signal_strength ?? 0)}
                        </span>
                        <span className="text-xs text-slate-500">
                          {article.source || "Unknown source"}
                        </span>
                        <span className="text-xs text-slate-400">
                          {formatDate(article.published_at)}
                        </span>
                      </div>
                      <a
                        href={article.url || "#"}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="mt-2 block text-sm font-medium text-blue-700 hover:underline"
                      >
                        {article.title || "Open article"}
                      </a>
                      <p className="mt-1 text-xs text-slate-600">
                        {article.relevance_reason || article.signal_reason || "No additional explanation."}
                      </p>
                    </article>
                  ))}
                </div>
              ) : (
                <p className="mt-3 text-sm text-slate-400">No news articles returned.</p>
              )}
            </section>
          </div>
        ) : null}
      </div>
    </div>
  );
}

function MetricItem({ label, value }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
      <p className="text-xs text-slate-500">{label}</p>
      <p className="mt-1 font-medium">{formatValue(value)}</p>
    </div>
  );
}

function ScoreItem({ label, value }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
      <p className="text-xs text-slate-500">{label}</p>
      <p className="mt-1 text-lg font-semibold">{Number(value ?? 0).toFixed(3)}</p>
    </div>
  );
}

function formatValue(value) {
  if (value === null || value === undefined || value === "") return "-";
  if (typeof value === "number") return Number(value).toFixed(3);
  return String(value);
}

function percentOrDash(value) {
  if (value === null || value === undefined) return "-";
  return `${(Number(value) * 100).toFixed(2)}%`;
}

function formatDate(value) {
  if (!value) return "-";
  const dt = new Date(value);
  if (Number.isNaN(dt.getTime())) return "-";
  return dt.toLocaleString();
}

function signalBadge(signal) {
  const normalized = String(signal || "neutral").toLowerCase();
  if (normalized === "bullish") return "bg-emerald-100 text-emerald-700";
  if (normalized === "bearish") return "bg-rose-100 text-rose-700";
  return "bg-amber-100 text-amber-700";
}

export default App;
