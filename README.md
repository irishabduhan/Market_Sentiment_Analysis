# Market Sentiment Analysis & Analytics

A modular, research-backed financial engine designed to download market prices, aggregate and clean news headlines, compute advanced topic-weighted sentiments, and calculate correlation coefficients against future asset returns.

This project is built using **agentic engineering practices**, meaning its directory structure, configurations, and verification scripts are optimized for seamless collaboration between human developers and AI coding assistants.

---

## Key Features

1. **Advanced Daily Sentiment Aggregation** (`SentimentAggregator`):
   - **Topic Filtering**: Classifies headlines into 7 distinct categories (e.g. *Earnings*, *Legal*, *M&A*, *Macro*) using compiled word boundary regular expressions and applies custom impact weights.
   - **Asymmetric Weighting ("Bad News Bias")**: Multiplies negative sentiment scores by `1.3×` to reflect market loss aversion.
   - **Volume Weighting**: Scales daily sentiment by log article density to separate high-volume consensus signals from low-volume noise: $\sum \text{Score} / \ln(N_{\text{articles}} + 1)$.
   - **Sentiment Dispersion**: Calculates daily score standard deviation on multi-article days to represent analyst disagreement.
2. **Sentiment EMAs**: Computes 3-day and 7-day Exponential Moving Averages (EMA) of daily weighted scores on a continuous timeline.
3. **Correlation Analysis**: Correlates daily plain, weighted, and EMA sentiment metrics against $T+1$ and $T+5$ day forward returns.
4. **Commodity Futures & Benchmarks Support**: Maps raw tickers (e.g. `GC=F`, `CL=F`, `^NSEI`) to human search terms (e.g. `"gold price"`, `"crude oil price"`, `"Nifty 50"`) to execute optimized news queries.
5. **Interactive Dashboard**: Streamlit interface containing double-row KPI metrics, interactive Plotly price candlestick charts overlaid with EMA lines, dispersion indicators, category distribution bars, and an articles table with clickable source links and category filtering.

Commodity prices are not tracked in the dashboard.

---

## Directory Structure

```
Market_Sentiment_Analysis/
├── .agents/                    # Workspace agent customizations
│   └── AGENTS.md               # Rules and coding standards for the AI agent
├── .gitignore                  # Git ignore patterns
├── README.md                   # Project overview & instructions (This file)
├── docs/                       # Architectural & design documentation
│   └── architecture.md         # System design, formulas, and schema diagrams
├── scripts/                    # Platform-agnostic shell and PowerShell scripts
│   ├── setup.ps1               # Set up dev environment (venvs, dependencies)
│   ├── test.ps1                # Run automated unit/integration tests
│   └── lint.ps1                # Lint and format code (Black, Flake8, Mypy)
├── src/                        # Main source code
│   ├── ingestion/              # Data collection (prices & headlines)
│   ├── processing/             # Sentiment analysis scorers & models
│   ├── storage/                # Database Manager (SQLite)
│   ├── analytics/              # Aggregation & correlation calculators
│   └── frontend/               # Streamlit dashboard UI
└── tests/                      # Automated test suite mirroring src/
```

---

## Getting Started

### 1. Developer Setup
Run the setup script to configure your local Python virtual environment and install dependencies:
```powershell
./scripts/setup.ps1
```

### 2. Running Tests
Run the automated test suite to verify code correctness:
```powershell
./scripts/test.ps1
```

### 3. Linting and Formatting
To verify styling rules and automatically format files:
```powershell
./scripts/lint.ps1
```

### 4. Running the Streamlit Dashboard
To launch the interactive visual dashboard and explore price-sentiment charts:
```powershell
.\.venv\Scripts\streamlit.exe run src/frontend/dashboard.py
```
This starts the local web server pointing to `http://localhost:8501/`.

---

## Agentic Engineering Instructions
When working in this repository:
1. **Always read [.agents/AGENTS.md](file:///c:/Users/risha/Desktop/Market_Sentiment_Analysis/.agents/AGENTS.md)** to align on the coding rules.
2. **Consult [docs/architecture.md](file:///c:/Users/risha/Desktop/Market_Sentiment_Analysis/docs/architecture.md)** to understand component relationships, math equations, and schemas.
3. **Run `scripts/test.ps1` and `scripts/lint.ps1`** before marking any task as complete.
