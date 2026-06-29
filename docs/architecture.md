# System Architecture Overview

This document outlines the core architectural components, directory structure, data models, and calculations of the Market Sentiment Analysis system.

## Conceptual Architecture

```mermaid
graph TD
    subgraph Data Sources
        News[Yahoo Finance RSS / Google News]
        Market[yfinance historical price data]
    end

    subgraph Data Ingestion & Storage
        Ingest_P[Stock Downloader]
        Ingest_N[News Aggregator]
        DB[(SQLite DB: market_sentiment.db)]
    end

    subgraph Sentiment Analysis Engine
        Scorer[Sentiment Scorer]
        Model[NLP Models: FinBERT / DistilRoBERTa]
    end

    subgraph Advanced Aggregation & Analytics
        Aggregator[Sentiment Aggregator]
        Analyzer[Correlation Analyzer]
    end

    subgraph Presentation Layer
        UI[Interactive Streamlit Dashboard]
    end

    %% Data Flows
    Market --> Ingest_P
    News --> Ingest_N
    
    Ingest_P --> DB
    Ingest_N --> DB
    
    DB --> Scorer
    Scorer --> Model
    Model --> DB
    
    DB --> Aggregator
    Aggregator --> Analyzer
    Analyzer --> UI
```

---

## Directory Organization

The workspace is organized into modular directories under `src/`:

```
Market_Sentiment_Analysis/
├── config.json                 # Shared pipeline configuration
├── data/                       # Local SQLite databases
├── docs/                       # Architectural and decision documents
├── scripts/                    # lint.ps1, test.ps1 verification scripts
├── src/
│   ├── config.py               # Shared config loader and updater
│   ├── ingestion/              # Data collection (prices & headlines)
│   ├── processing/             # Sentiment analysis scorers & models
│   ├── storage/                # SQLite DatabaseManager
│   ├── analytics/              # Enriched aggregation & correlation computation
│   └── frontend/               # Streamlit dashboard
└── tests/                      # Automated unit & integration tests
```

---

## Component Responsibilities

### 1. Data Ingestion (`src/ingestion/`)
- **Stock Downloader** (`stock_downloader.py`): Ingests historical OHLCV data using the `yfinance` library.
- **News Aggregator** (`news_aggregator.py`): Queries headlines from RSS/Google News feeds, implementing daily filters to parse chronological feeds without look-ahead bias. Resolves raw Yahoo Finance ticker symbols (e.g. `GC=F`, `CL=F`, `^NSEI`) into clean, search-engine-friendly keywords (`"gold price"`, `"crude oil price"`, `"Nifty 50"`) to fetch highly relevant news.

### 2. Processing Engine (`src/processing/`)
- **Sentiment Scorer** (`sentiment_scorer.py`): Provides a unified interface managing underlying models.
- **Scoring Models** (`models/`):
  - `DistilRoBERTaSentimentScorer`: Wraps `distilroberta-finetuned-financial-news`.
  - `FinBERTSentimentScorer`: Wraps `ProsusAI/finbert`.
  - Returns raw probabilities for positive, negative, and neutral classes, computing a unified score: `positive_prob - negative_prob` in range `[-1.0, +1.0]`.

### 3. Advanced Aggregation & Analytics (`src/analytics/`)
- **Sentiment Aggregator** (`sentiment_aggregator.py`): Converts individual raw article scores into daily aggregated signals using four advanced logic rules:
  1. **Topic Filtering (Category-Specific Weighting)**: Categorizes headlines using word-boundary regular expressions and applies impact weights:
     - *Earnings/Revenue*: `1.5`
     - *Legal/Regulatory*: `1.4`
     - *M&A*: `1.3`
     - *Macro/Rates*: `1.2`
     - *Product Launch*: `1.0`
     - *Leadership*: `0.7`
     - *General/Marketing*: `0.2`
  2. **Asymmetric Negative Weighting**: Amplifies negative scores by `1.3` to reflect market loss aversion.
  3. **Volume Weighting**: Scales daily sentiment by log article count to distinguish high-volume signals from low-volume noise:
     $$\text{Weighted Daily Score} = \frac{\sum (\text{Raw Score} \times \text{Asymmetric Bias} \times \text{Topic Weight})}{\ln(N_{\text{articles}} + 1)}$$
  4. **Sentiment Dispersion**: Calculates the standard deviation of raw scores on days with $\ge 2$ articles to serve as a volatility proxy.
- **Correlation Analyzer** (`correlation_analyzer.py`): Aligns daily prices with enriched daily sentiments.
  - **Sentiment EMAs**: Merges daily sentiment values onto the full trading day timeline (neutralizing missing news days to `0.0`) and calculates continuous 3-day and 7-day Exponential Moving Averages (EMA):
    $$\text{EMA}_t = \alpha \times \text{Weighted Daily Score}_t + (1 - \alpha) \times \text{EMA}_{t-1}$$
    where $\alpha = \frac{2}{\text{span} + 1}$ ($\alpha = 0.5$ for 3-day, $\alpha = 0.25$ for 7-day).
  - **Metric Output**: Computes Pearson correlation coefficients over $T+1$ and $T+5$ day forward returns for plain mean, advanced weighted, and 3-day and 7-day EMAs.

### 4. Interactive Presentation (`src/frontend/`)
- **Dashboard** (`dashboard.py`): Displays price candlesticks, overlays 3-day and 7-day Sentiment EMA trend lines, renders dispersion indicators, category distribution bars, and the recent articles table. Users can click any topic category bar in the chart to filter the articles table. The table displays date-only timestamps, a single merged sentiment label `{-1, 0, 1}`, and clickable source links.

---

## Data Models (SQLite Schema)

### `prices` Table
Stores historical equity price records:
- `ticker` (TEXT, PK)
- `date` (TEXT, PK) — `YYYY-MM-DD`
- `open` / `high` / `low` / `close` (REAL)
- `volume` (INTEGER)

### `news_sentiment` Table
Stores analyzed headline sentiment records:
- `url` (TEXT, PK)
- `ticker` (TEXT)
- `published_at` (TEXT) — ISO 8601 Timestamp
- `title` (TEXT)
- `source` (TEXT)
- `score` / `positive` / `negative` / `neutral` (REAL)

