# System Architecture Overview

This document outlines the core architectural components and data flow for the Market Sentiment Analysis system.

## Conceptual Architecture

```mermaid
graph TD
    subgraph Data Sources
        News[News APIs / Web Scraping]
        Social[Social Media APIs e.g. Reddit]
        Market[Market Data APIs e.g. Yahoo Finance]
    end

    subgraph Data Ingestion & Storage
        Ingest[Data Ingestion Pipeline]
        DB[(Local SQLite / JSON Storage)]
    end

    subgraph Sentiment Analysis Engine
        NLP[Text Preprocessing & NLP Pipeline]
        Model[Sentiment Scoring Model e.g. FinBERT / VADER]
    end

    subgraph Analytics & UI
        Analytics[Correlation & aggregation engine]
        UI[Dashboard / CLI Visualization]
    end

    %% Data Flows
    News --> Ingest
    Social --> Ingest
    Market --> Ingest
    
    Ingest --> DB
    DB --> NLP
    NLP --> Model
    Model --> DB
    
    DB --> Analytics
    Analytics --> UI
```

---

## Component Responsibilities

### 1. Ingestion Pipeline (`src/backend/ingestion/`)
- Interacts with public endpoints (Yahoo Finance, Google News RSS, etc.).
- Handles API rate-limiting, error retries, and data validation.
- Standardizes raw payloads before storing them.
- **News Backfiller** (`backfill_news.py`): Performs day-by-day queries using custom search operators (`after:` and `before:`) to pull historical headlines for backtesting and correlation verification.

### 2. Processing Engine (`src/backend/processing/`)
- Cleans and normalizes text (removes noise, handles tokenization).
- Implements sentiment scoring models. Returns a polarity score (e.g., range [-1, 1] representing negative to positive sentiment).

### 3. Analytics Pipeline (`src/backend/analytics/`)
- Computes aggregations over different time windows (daily, weekly, hourly).
- Computes correlation metrics between historical market returns and sentiment index changes.

### 4. Presentation / User Interface (`src/frontend/` or `src/backend/cli/`)
- Visualizes the alignment between price movements and sentiment trends.
- Displays sentiment dashboards, alerts, or summaries.

---

## Architectural Decision Records (ADRs)
When major design changes are made:
1. Document them inside `docs/decisions/` following the ADR format:
   - **Title**: e.g., `ADR-0001-use-sqlite.md`
   - **Context**: What problem are we solving?
   - **Decision**: What is the chosen solution?
   - **Consequences**: What are the trade-offs?
