# Market Sentiment Analysis

A project designed to gather financial data, news headlines, and social media sentiment to analyze and predict market trends.

This project is built using **agentic engineering practices**, meaning its directory structure, configurations, and scripts are optimized for seamless collaboration between human developers and AI coding assistants.

---

## Directory Structure

```
Market_Sentiment_Analysis/
├── .agents/                    # Workspace agent customizations
│   └── AGENTS.md               # Rules and coding standards for the AI agent
├── .gitignore                  # Git ignore patterns
├── README.md                   # Project overview & agent instructions (This file)
├── docs/                       # Architectural & design documentation
│   ├── architecture.md         # System design and component diagrams
│   └── decisions/              # Architecture Decision Records (ADRs)
├── scripts/                    # Platform-agnostic shell and PowerShell scripts
│   ├── setup.ps1               # Set up development environment (venvs, node_modules)
│   ├── test.ps1                # Run unit and integration tests
│   └── lint.ps1                # Lint and format code
├── src/                        # Main source code
│   ├── backend/                # Data pipelines, sentiment models, APIs
│   └── frontend/               # User interface for data visualization (if applicable)
└── tests/                      # Automated test suite
    ├── backend/                # Backend unit/integration tests
    └── frontend/               # Frontend tests
```

---

## Getting Started

### 1. Developer Setup
Run the setup script to configure your local Python virtual environment, install dependencies, and setup node modules:
```powershell
./scripts/setup.ps1
```

### 2. Running Tests
Run the test suite to verify code changes:
```powershell
./scripts/test.ps1
```

### 3. Linting and Formatting
To verify styling rules and automatically format files:
```powershell
./scripts/lint.ps1
```

### 4. Backfilling Historical News
To run correlation analysis on a rich historical news dataset, you can backfill news articles for a ticker (e.g. `AAPL`) for the last `N` days:
```powershell
.\.venv\Scripts\python.exe src/backend/ingestion/backfill_news.py --ticker AAPL --days 30
```

### 5. Running the Streamlit Dashboard
To launch the interactive visual dashboard and explore price-sentiment charts:
```powershell
.\.venv\Scripts\streamlit.exe run src/frontend/dashboard.py
```
This will start a local server and automatically open a web browser window pointing to `http://localhost:8501/`.

---

## Agentic Engineering Instructions
When working in this repository:
1. **Always read [.agents/AGENTS.md](file:///c:/Users/risha/Desktop/Market_Sentiment_Analysis/.agents/AGENTS.md)** to align on the coding rules.
2. **Consult [docs/architecture.md](file:///c:/Users/risha/Desktop/Market_Sentiment_Analysis/docs/architecture.md)** to understand component relationships before designing new modules.
3. **Run `scripts/test.ps1` and `scripts/lint.ps1`** before marking any task as complete.
