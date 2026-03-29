# Financial AI Analyzer

Multi-agent stock analysis system for Indian markets (NSE/BSE), with:

- News collection + scoring + LLM relevance
- Article-level signal generation
- Fundamental and technical analysis
- Synthesis into final decision
- FastAPI backend
- React + Tailwind frontend
- Watchlist support

---

## 1) Project Structure

```text
pp/
├─ Agents/
│  ├─ news_fetch_agent.py
│  ├─ relevance_agent.py
│  ├─ signal_agent.py
│  ├─ fundamental_agent.py
│  ├─ technical_agent.py
│  └─ synthesis_agent.py
├─ core/
│  ├─ pipeline.py
│  ├─ config.py
│  └─ llm.py
├─ api/
│  └─ main.py
├─ frontend/
│  ├─ src/App.jsx
│  └─ ... (Vite + Tailwind app)
├─ data/
│  └─ watchlist.json
└─ tests/
```

---

## 2) Prerequisites

- Python 3.10+ (3.11+ recommended)
- Node.js 18+ (Node 20 recommended)
- npm

---

## 3) Backend Setup

From project root:

```bash
cd /home/pinak/pp
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install fastapi uvicorn yfinance requests python-dotenv google-genai
```

### Environment Variables

Create `.env` at project root:

```env
GEMINI_API_KEY=your_key_here
```

If `GEMINI_API_KEY` is missing, pipeline still runs (LLM relevance is skipped gracefully).

---

## 4) Run Backend

```bash
cd /home/pinak/pp
source .venv/bin/activate
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Useful URLs:

- API root: [http://127.0.0.1:8000/](http://127.0.0.1:8000/)
- Swagger docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## 5) Frontend Setup

```bash
cd /home/pinak/pp/frontend
npm install
npm run dev
```

Open the URL Vite prints (usually `http://127.0.0.1:5173`).

### WSL Note (Important)

If you see UNC/CMD errors (`\\wsl.localhost... UNC paths are not supported`), you are running Windows npm against WSL files. Use Linux Node/npm inside WSL and reinstall dependencies.

---

## 6) How to Use

### A) From Frontend

1. Enter ticker (e.g., `TCS.NS`)
2. Click **Analyze**
3. Review:
   - Summary decision
   - Factors (bullish/bearish/neutral)
   - Fundamental + technical metrics
   - Scores
   - Clickable news links

### B) From API directly

```bash
curl -X POST "http://127.0.0.1:8000/analyze" \
  -H "Content-Type: application/json" \
  -d '{"ticker":"TCS.NS"}'
```

---

## 7) Watchlist Endpoints

- `GET /watchlist`
- `POST /watchlist/add` with `{ "ticker": "TCS.NS" }`
- `POST /watchlist/remove` with `{ "ticker": "TCS.NS" }`
- `POST /watchlist/analyze-all`

Storage file:

- `data/watchlist.json`

---

## 8) Pipeline Flow

`run_full_pipeline(ticker)` executes:

1. News fetch (`NewsFetchAgent`)
2. LLM relevance (limited top-N, cost-optimized)
3. Article signals (`SignalAgent`)
4. Fundamental analysis (`FundamentalAgent`)
5. Technical analysis (`TechnicalAgent`)
6. Synthesis (`SynthesisAgent`)
7. Returns UI/API-ready JSON

---

## 9) Architecture Explained

### Agent Responsibilities

- **NewsFetchAgent**
  - Collects broad news from multiple feeds
  - Creates raw + ranked article sets
  - Maintains diagnostics

- **RelevanceAgent**
  - Uses Gemini LLM for relevance reasoning
  - Adds impact level/type and confidence
  - Safe fallback on failure

- **SignalAgent**
  - Converts sentiment/relevance context into article-level directional signal
  - Adds signal strength and reason

- **FundamentalAgent**
  - Pulls PE, growth, margin, EPS from `yfinance`
  - Returns ticker-level fundamental signal

- **TechnicalAgent**
  - Uses 3-month prices
  - Computes RSI(14), MA(50), trend
  - Returns ticker-level technical signal

- **SynthesisAgent**
  - Combines filtered news + fundamentals + technicals
  - Produces final decision, confidence, factors, insight

### Backend/API Layer

- FastAPI (`api/main.py`) exposes analysis + watchlist endpoints
- Adds validation, timeout, and error handling
- CORS enabled for frontend integration

### Frontend Layer

- React + Tailwind SPA
- Watchlist management
- One-click analysis by ticker
- Human-readable cards + clickable news links

---

## 10) Testing

Run unit tests:

```bash
cd /home/pinak/pp
python -m unittest tests/test_news_fetch_agent.py \
  tests/test_relevance_agent.py \
  tests/test_signal_agent.py \
  tests/test_synthesis_agent.py
```

---

## 11) Troubleshooting

- **`/watchlist` returns 404**
  - Restart backend; old server process is running old code.

- **`Could not add ticker` in UI**
  - Check backend is running and watchlist endpoints are visible in `/docs`.

- **LLM not used**
  - Ensure `.env` exists at project root and contains `GEMINI_API_KEY`.

- **Frontend npm issues in WSL**
  - Ensure WSL/Linux Node/npm are used (not Windows CMD/npm).

