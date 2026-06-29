import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import sys
import yfinance as yf
from datetime import datetime, timedelta
import time

# Ensure root is in system path for imports
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config, update_config  # noqa: E402
from src.storage.db_manager import DatabaseManager  # noqa: E402
from src.analytics.correlation_analyzer import CorrelationAnalyzer  # noqa: E402

st.set_page_config(
    page_title="Market Sentiment Analysis Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling for Premium Aesthetics
st.markdown(
    """
    <style>
    .main {
        background-color: #0f111a;
        color: #ffffff;
    }
    .stMetric {
        background-color: #1a1c24;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #2d313f;
    }
    </style>
""",
    unsafe_allow_html=True,
)


def search_stock_tickers(company_name: str):
    """
    Searches Yahoo Finance for matching stock tickers based on company name.
    """
    if not company_name.strip():
        return []

    results = yf.Search(company_name).quotes or []

    # Suffix logic for Indian stocks
    if " " not in company_name and "." not in company_name:
        for suffix in [".NS", ".BO"]:
            try:
                suffix_results = yf.Search(f"{company_name}{suffix}").quotes
                if suffix_results:
                    results.extend(suffix_results)
            except Exception:
                pass

    seen_symbols = set()
    valid_quotes = []
    for q in results:
        symbol = q.get("symbol")
        if symbol and symbol not in seen_symbols:
            seen_symbols.add(symbol)
            valid_quotes.append(q)
    return valid_quotes


# Cache database connection
@st.cache_resource
def get_db_manager(db_path: str) -> DatabaseManager:
    return DatabaseManager(db_path=db_path)


# Load config at startup
config = load_config()
db_manager = get_db_manager(config.get("db_path", "data/verify_sentiment.db"))

st.title("📈 Stock Market Sentiment & Correlation Dashboard")
st.markdown(
    "Analyze how financial news sentiments correlate with future price movements."
)

# Initialize Session State
if "selected_ticker" not in st.session_state:
    st.session_state["selected_ticker"] = config.get("ticker", "AAPL")
if "search_results" not in st.session_state:
    st.session_state["search_results"] = []
if "search_options" not in st.session_state:
    st.session_state["search_options"] = []
if "search_query" not in st.session_state:
    st.session_state["search_query"] = ""
if "chart_version" not in st.session_state:
    st.session_state["chart_version"] = 0

# Get active model info
active_model = config.get("sentiment_model", "distilroberta")
model_identifier = config.get("models", {}).get(active_model, "Unknown")
st.caption(f"**Active Ingestion Model:** `{active_model}` ({model_identifier})")

# Get available tickers in DB
with db_manager._get_connection() as conn:
    cursor = conn.cursor()
    cursor.execute(
        "SELECT DISTINCT ticker FROM prices "
        "UNION SELECT DISTINCT ticker FROM news_sentiment"
    )
    rows = cursor.fetchall()
    tickers = [row[0] for row in rows]

if not tickers:
    tickers = config.get("tickers", ["AAPL", "^NSEI"])

# Sidebar Inputs
st.sidebar.header("📊 Filter Controls")

# Model Selector (updates config.json)
model_options = list(config.get("models", {}).keys())
try:
    default_model_idx = model_options.index(active_model)
except ValueError:
    default_model_idx = 0

selected_model = st.sidebar.selectbox(
    "Select active model",
    model_options,
    index=default_model_idx,
    help=(
        "Changing this saves the active model to config.json "
        "for future ingestion runs."
    ),
)

if selected_model != active_model:
    update_config({"sentiment_model": selected_model})
    st.sidebar.success(f"Config updated to model: {selected_model}")
    st.rerun()

# Ticker Selector
default_ticker = st.session_state["selected_ticker"]
try:
    default_ticker_idx = tickers.index(default_ticker)
except ValueError:
    tickers.append(default_ticker)
    default_ticker_idx = len(tickers) - 1

selected_ticker = st.sidebar.selectbox(
    "Select Asset Ticker", tickers, index=default_ticker_idx
)
st.session_state["selected_ticker"] = selected_ticker

# Date Picker (Default from config)
try:
    default_start_date = pd.to_datetime(config.get("start_date", "2026-01-01"))
except Exception:
    default_start_date = pd.to_datetime("2026-01-01")

try:
    default_end_date = pd.to_datetime(config.get("end_date", "2026-06-28"))
except Exception:
    default_end_date = pd.to_datetime("2026-06-28")


if "view_start_date" not in st.session_state or st.session_state.get(
    "date_updated_by_pipeline", False
):
    st.session_state["view_start_date"] = default_start_date
if "view_end_date" not in st.session_state or st.session_state.get(
    "date_updated_by_pipeline", False
):
    st.session_state["view_end_date"] = default_end_date
    st.session_state["date_updated_by_pipeline"] = False

start_date = st.sidebar.date_input("Start Date", key="view_start_date")
end_date = st.sidebar.date_input("End Date", key="view_end_date")

# Load data based on selection
start_str = start_date.strftime("%Y-%m-%d")
end_str = end_date.strftime("%Y-%m-%d")


# Sidebar Expander for Ingest & Run Pipeline
with st.sidebar.expander("🔍 Ingest & Run Pipeline", expanded=False):
    st.write("### Search Yahoo Finance")
    company_query = st.text_input(
        "Enter Company Name",
        value=st.session_state["search_query"],
        placeholder="e.g. Reliance, Apple...",
        help="Search for a company to find its stock ticker symbol.",
    )

    search_col1, search_col2 = st.columns(2)
    with search_col1:
        if st.button("Search", use_container_width=True):
            if company_query.strip():
                with st.spinner("Searching..."):
                    valid_quotes = search_stock_tickers(company_query)
                    if valid_quotes:
                        options = []
                        for q in valid_quotes:
                            symbol = q.get("symbol", "")
                            name = (
                                q.get("longname")
                                or q.get("shortname")
                                or "Unknown Company"
                            )
                            exch = (
                                q.get("exchDisp")
                                or q.get("exchange")
                                or "Unknown Exchange"
                            )
                            options.append(f"{symbol} ({name} - {exch})")
                        st.session_state["search_results"] = valid_quotes
                        st.session_state["search_options"] = options
                        st.session_state["search_query"] = company_query
                        st.rerun()
                    else:
                        st.warning("No stock symbols found.")
                        st.session_state["search_results"] = []
                        st.session_state["search_options"] = []
            else:
                st.warning("Please enter a company name.")
    with search_col2:
        if st.button("Clear Search", use_container_width=True):
            st.session_state["search_results"] = []
            st.session_state["search_options"] = []
            st.session_state["search_query"] = ""
            st.rerun()

    # Dropdown for selecting ticker from search
    chosen_ticker = None
    if st.session_state["search_options"]:
        selected_option = st.selectbox(
            "Select stock from results",
            st.session_state["search_options"],
            key="selected_search_option",
        )
        idx = st.session_state["search_options"].index(selected_option)
        chosen_ticker = st.session_state["search_results"][idx].get("symbol")
        st.info(f"Selected: **{chosen_ticker}**")

    st.write("---")
    st.write("### Pipeline Configuration")

    # 2. Date Pickers for pipeline run
    default_pipe_start = pd.to_datetime(config.get("start_date", "2026-01-01"))
    default_pipe_end = pd.to_datetime(config.get("end_date", "2026-06-29"))

    pipe_start = st.date_input(
        "Pipeline Start Date", default_pipe_start, key="pipe_start"
    )
    pipe_end = st.date_input("Pipeline End Date", default_pipe_end, key="pipe_end")

    # 3. News Limit per day
    pipe_limit = st.number_input(
        "News Limit per day",
        min_value=1,
        max_value=50,
        value=int(config.get("news_limit_per_day", 10)),
        key="pipe_limit",
    )

    # 4. Sentiment Model Selection
    pipe_model = st.selectbox(
        "Sentiment Model",
        model_options,
        index=default_model_idx,
        key="pipe_model",
    )

    # 5. Database Path
    pipe_db_path = st.text_input(
        "SQLite Database Path",
        value=config.get("db_path", "data/verify_sentiment.db"),
        key="pipe_db_path",
    )

    ticker_to_run = chosen_ticker if chosen_ticker else selected_ticker

    if st.button("Run Ingestion Pipeline 🚀", use_container_width=True):
        if not ticker_to_run:
            st.error("Please search/select a ticker first.")
        else:
            # Let's import the necessary pipeline components
            from src.ingestion.stock_downloader import StockDownloader
            from src.ingestion.news_aggregator import NewsAggregator
            from src.processing.sentiment_scorer import SentimentScorer

            run_start_str = pipe_start.strftime("%Y-%m-%d")
            run_end_str = pipe_end.strftime("%Y-%m-%d")

            with st.status(
                f"Running pipeline for {ticker_to_run}...", expanded=True
            ) as status:
                status.write(f"Connecting to database at `{pipe_db_path}`...")
                temp_db_manager = DatabaseManager(db_path=pipe_db_path)

                status.write(
                    f"Downloading stock price history for `{ticker_to_run}` "
                    f"({run_start_str} to {run_end_str})..."
                )
                try:
                    downloader = StockDownloader()
                    prices_df = downloader.fetch_history(
                        ticker_to_run, run_start_str, run_end_str
                    )
                    temp_db_manager.save_prices(ticker_to_run, prices_df)
                    status.write(f"Successfully saved {len(prices_df)} price records.")
                except Exception as e:
                    status.update(label="Pipeline Failed!", state="error")
                    st.error(f"Failed to download stock prices: {e}")
                    temp_db_manager.close()
                    st.stop()

                # Fetch/backfill news for each trading day
                trading_dates = sorted(prices_df["date"].astype(str).tolist())
                status.write(
                    f"Found {len(trading_dates)} trading dates. "
                    f"Loading sentiment scorer model `{pipe_model}`..."
                )

                try:
                    scorer = SentimentScorer(model_type=pipe_model)
                    news_aggregator = NewsAggregator()
                except Exception as e:
                    status.update(label="Pipeline Failed!", state="error")
                    st.error(f"Failed to load sentiment model: {e}")
                    temp_db_manager.close()
                    st.stop()

                # Check which dates already have news sentiments to avoid duplicate work
                with temp_db_manager._get_connection() as conn:
                    cursor = conn.cursor()
                    cursor.execute(
                        "SELECT DISTINCT substr(published_at, 1, 10) as date "
                        "FROM news_sentiment WHERE ticker = ?",
                        (ticker_to_run,),
                    )
                    existing_dates = {row[0] for row in cursor.fetchall()}

                status.write("Starting news and sentiment ingestion...")
                progress_bar = st.progress(0.0)

                backfilled_count = 0
                for idx, date_str in enumerate(trading_dates):
                    if date_str in existing_dates:
                        status.write(f"Skipping {date_str} (sentiments already exist).")
                        progress_bar.progress((idx + 1) / len(trading_dates))
                        continue

                    status.write(f"Aggregating & scoring news for {date_str}...")
                    start_dt = datetime.strptime(date_str, "%Y-%m-%d")
                    end_dt = start_dt + timedelta(days=1)
                    end_date_str = end_dt.strftime("%Y-%m-%d")

                    news = news_aggregator.fetch_ticker_news(
                        ticker_to_run,
                        limit=pipe_limit,
                        start_date=date_str,
                        end_date=end_date_str,
                    )

                    if news:
                        news_with_sentiment = scorer.analyze_news(news)
                        temp_db_manager.save_news_sentiment(
                            ticker_to_run, news_with_sentiment
                        )
                        backfilled_count += 1
                    else:
                        status.write(f"No news headlines found for {date_str}.")

                    progress_bar.progress((idx + 1) / len(trading_dates))
                    time.sleep(0.1)  # Polite sleep

                temp_db_manager.close()
                status.update(
                    label="Pipeline execution completed successfully!", state="complete"
                )

            # Update configuration file config.json with run details
            new_config_details = {
                "ticker": ticker_to_run,
                "start_date": run_start_str,
                "end_date": run_end_str,
                "news_limit_per_day": pipe_limit,
                "sentiment_model": pipe_model,
                "db_path": pipe_db_path,
                "tickers": list(set(config.get("tickers", []) + [ticker_to_run])),
            }
            update_config(new_config_details)

            # Switch view parameters to match the newly run pipeline
            st.session_state["selected_ticker"] = ticker_to_run
            st.session_state["view_start_date"] = pipe_start
            st.session_state["view_end_date"] = pipe_end
            st.session_state["date_updated_by_pipeline"] = True

            # Clear search state on success
            st.session_state["search_results"] = []
            st.session_state["search_options"] = []
            st.session_state["search_query"] = ""

            st.success(
                f"Pipeline finished! Updated config and displaying {ticker_to_run}."
            )
            st.rerun()


price_df = db_manager.get_prices(selected_ticker, start_str, end_str)
news_list = db_manager.get_news_sentiment(selected_ticker, start_str, end_str)

if price_df.empty:
    st.warning(
        f"No stock price data found for {selected_ticker} in "
        f"the selected range ({start_str} to {end_str})."
    )
else:
    # ── Enriched Correlation via SentimentAggregator ──────────────────
    from src.analytics.sentiment_aggregator import SentimentAggregator  # noqa: E402

    aggregator = SentimentAggregator()
    daily_sent_df = (
        aggregator.aggregate_daily(news_list) if news_list else pd.DataFrame()
    )

    analyzer = CorrelationAnalyzer(db_manager)
    metrics = analyzer.compute_correlation(selected_ticker, start_str, end_str)

    # ── KPI Row ────────────────────────────────────────────────────────
    col1, col2, col3, col4, col5, col6 = st.columns(6)

    with col1:
        st.metric("Trading Days", len(price_df))
    with col2:
        st.metric("News Days", metrics["merged_news_days"])

    def _corr_metric(container, label: str, val: float) -> None:
        if val > 0.05:
            delta_txt, delta_col = "Positive", "normal"
        elif val < -0.05:
            delta_txt, delta_col = "Negative", "inverse"
        else:
            delta_txt, delta_col = "Neutral", "off"
        container.metric(label, f"{val:.4f}", delta=delta_txt, delta_color=delta_col)

    with col3:
        _corr_metric(col3, "Pearson T+1 (mean)", metrics["pearson_t_plus_1"])
    with col4:
        _corr_metric(col4, "Pearson T+5 (mean)", metrics["pearson_t_plus_5"])
    with col5:
        _corr_metric(
            col5,
            "Weighted Corr T+1 ⚡",
            metrics["pearson_weighted_t_plus_1"],
        )
    with col6:
        _corr_metric(
            col6,
            "Weighted Corr T+5 ⚡",
            metrics["pearson_weighted_t_plus_5"],
        )

    # ── KPI Row 2 (EMA Correlations) ───────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    col_ema1, col_ema2, col_ema3, col_ema4 = st.columns(4)
    with col_ema1:
        _corr_metric(col_ema1, "3d EMA Corr T+1 📈", metrics["pearson_ema3_t_plus_1"])
    with col_ema2:
        _corr_metric(col_ema2, "3d EMA Corr T+5 📈", metrics["pearson_ema3_t_plus_5"])
    with col_ema3:
        _corr_metric(col_ema3, "7d EMA Corr T+1 📈", metrics["pearson_ema7_t_plus_1"])
    with col_ema4:
        _corr_metric(col_ema4, "7d EMA Corr T+5 📈", metrics["pearson_ema7_t_plus_5"])

    st.markdown("---")

    # ── Time-Series Visualizer ─────────────────────────────────────────
    st.subheader("📈 Time-Series Visualizer")

    if not daily_sent_df.empty:
        price_df["date"] = price_df["date"].astype(str)
        daily_sent_df["date"] = daily_sent_df["date"].astype(str)

        # Read the full daily_sentiment array directly from the metrics output
        # to ensure the continuous EMA timeline (with zeroes) aligns properly.
        chart_df = pd.DataFrame(metrics["daily_sentiment"])

        # Align stock prices with this dataframe
        chart_df = pd.merge(
            chart_df,
            price_df[["date", "open", "high", "low", "close"]],
            on="date",
            how="left",
        )

        fig = make_subplots(specs=[[{"secondary_y": True}]])

        # Add Candlestick Stock Price chart
        fig.add_trace(
            go.Candlestick(
                x=chart_df["date"],
                open=chart_df["open"],
                high=chart_df["high"],
                low=chart_df["low"],
                close=chart_df["close"],
                name="Stock Price",
            ),
            secondary_y=False,
        )

        # Weighted sentiment bars (topic-weighted + bias-adjusted)
        chart_df["w_color"] = chart_df["weighted_score"].apply(
            lambda x: "#00e676" if x > 0 else "#ff1744" if x < 0 else "#555"
        )
        fig.add_trace(
            go.Bar(
                x=chart_df["date"],
                y=chart_df["weighted_score"],
                name="Weighted Sentiment ⚡",
                marker_color=chart_df["w_color"],
                opacity=0.4,
            ),
            secondary_y=True,
        )

        # Add 3-day Sentiment EMA Line
        fig.add_trace(
            go.Scatter(
                x=chart_df["date"],
                y=chart_df["weighted_ema_3"],
                name="3d Sentiment EMA 📈",
                line=dict(color="#ffa726", width=2.5),
                mode="lines",
            ),
            secondary_y=True,
        )

        # Add 7-day Sentiment EMA Line
        fig.add_trace(
            go.Scatter(
                x=chart_df["date"],
                y=chart_df["weighted_ema_7"],
                name="7d Sentiment EMA 📈",
                line=dict(color="#ce93d8", width=2.5),
                mode="lines",
            ),
            secondary_y=True,
        )

        fig.update_layout(
            title_text=(f"{selected_ticker} — Price vs. " "Weighted Sentiment & EMAs"),
            template="plotly_dark",
            paper_bgcolor="#111217",
            plot_bgcolor="#111217",
            legend=dict(
                orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1
            ),
            xaxis=dict(showgrid=False),
            xaxis_rangeslider_visible=False,
        )
        fig.update_yaxes(
            title_text="Stock Price ($/₹)",
            secondary_y=False,
            showgrid=True,
            gridcolor="#2d313f",
        )
        fig.update_yaxes(
            title_text="Sentiment Score & EMAs",
            secondary_y=True,
            showgrid=False,
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        fig = go.Figure(
            data=[
                go.Candlestick(
                    x=price_df["date"],
                    open=price_df["open"],
                    high=price_df["high"],
                    low=price_df["low"],
                    close=price_df["close"],
                    name="Stock Price",
                )
            ]
        )
        fig.update_layout(
            title_text=f"{selected_ticker} Price Chart (No Sentiment Data)",
            template="plotly_dark",
            paper_bgcolor="#111217",
            plot_bgcolor="#111217",
            xaxis_rangeslider_visible=False,
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Dispersion Chart ───────────────────────────────────────────────
    if not daily_sent_df.empty and "dispersion" in daily_sent_df.columns:
        st.markdown("---")
        st.subheader("🌊 Sentiment Dispersion — Analyst Disagreement")
        st.caption(
            "High dispersion signals divided market opinion — often a "
            "precursor to elevated price volatility."
        )
        disp_df = daily_sent_df[daily_sent_df["article_count"] > 1].copy()
        if not disp_df.empty:
            fig_disp = go.Figure()
            fig_disp.add_trace(
                go.Bar(
                    x=disp_df["date"],
                    y=disp_df["dispersion"],
                    name="Dispersion (std)",
                    marker_color="#ffa726",
                    opacity=0.85,
                )
            )
            fig_disp.update_layout(
                template="plotly_dark",
                paper_bgcolor="#111217",
                plot_bgcolor="#111217",
                yaxis_title="Score Std Dev",
                xaxis=dict(showgrid=False),
                showlegend=False,
            )
            st.plotly_chart(fig_disp, use_container_width=True)
        else:
            st.info(
                "Dispersion chart requires at least 2 articles on the same "
                "day. Run the pipeline with a higher news limit per day."
            )

    # ── Topic Breakdown ────────────────────────────────────────────────
    selected_topic = None
    if not daily_sent_df.empty and "dominant_topic" in daily_sent_df.columns:
        st.markdown("---")
        st.subheader("🏷️ Topic Breakdown — News Category Distribution")
        st.markdown(
            "*💡 Tip: Click on any colored bar below to filter the "
            "articles table to that topic category.*"
        )
        topic_counts: dict = {}
        for _, row in daily_sent_df.iterrows():
            breakdown = row.get("topic_breakdown", {})
            if isinstance(breakdown, dict):
                for cat, cnt in breakdown.items():
                    topic_counts[cat] = topic_counts.get(cat, 0) + cnt

        if topic_counts:
            topics_sorted = sorted(
                topic_counts.items(), key=lambda x: x[1], reverse=True
            )
            topic_labels = [t[0] for t in topics_sorted]
            topic_values = [t[1] for t in topics_sorted]

            TOPIC_COLORS = {
                "Earnings/Revenue": "#00e676",
                "Legal/Regulatory": "#ff1744",
                "M&A": "#40c4ff",
                "Macro/Rates": "#ffa726",
                "Product Launch": "#ce93d8",
                "Leadership": "#80cbc4",
                "General/Marketing": "#546e7a",
            }
            bar_colors = [TOPIC_COLORS.get(t, "#78909c") for t in topic_labels]

            fig_topic = go.Figure(
                go.Bar(
                    x=topic_labels,
                    y=topic_values,
                    marker_color=bar_colors,
                    text=topic_values,
                    textposition="outside",
                )
            )
            fig_topic.update_layout(
                template="plotly_dark",
                paper_bgcolor="#111217",
                plot_bgcolor="#111217",
                yaxis_title="Article Count",
                xaxis=dict(showgrid=False),
                showlegend=False,
            )

            # Enable selection detection on the chart
            chart_key = f"topic_chart_{st.session_state['chart_version']}"
            selection_event = st.plotly_chart(
                fig_topic,
                use_container_width=True,
                on_select="rerun",
                key=chart_key,
            )

            # Safely capture selected point
            if selection_event:
                selection = getattr(
                    selection_event, "selection", None
                ) or selection_event.get("selection", None)
                if selection:
                    points = getattr(selection, "points", None) or selection.get(
                        "points", None
                    )
                    if points and len(points) > 0:
                        selected_topic = points[0].get("x")

    st.markdown("---")

    # ── Articles Table ─────────────────────────────────────────────────
    if selected_topic:
        st.subheader(
            f"📰 Recent Articles & Headline Scores — Filtered: {selected_topic}"
        )
        col_lbl, col_btn = st.columns([5, 1])
        with col_lbl:
            st.info(f"Showing only articles under topic: **{selected_topic}**")
        with col_btn:
            if st.button("Clear Filter ❌", use_container_width=True):
                st.session_state["chart_version"] += 1
                st.rerun()
    else:
        st.subheader("📰 Recent Articles & Headline Scores")

    if news_list:
        # Re-enrich for display (adds topic column)
        enriched_news = aggregator.enrich_articles([dict(a) for a in news_list])

        # Filter by selected topic if clicked
        if selected_topic:
            enriched_news = [
                a for a in enriched_news if a.get("topic") == selected_topic
            ]

        if not enriched_news:
            st.info(f"No articles found for category: '{selected_topic}'.")
        else:
            table_data = []
            for article in enriched_news:
                s = article["sentiment"]

                # Combine pos, neg, neu into a single classification label {1, -1, 0}
                p_pos = s.get("positive", 0.0)
                p_neg = s.get("negative", 0.0)
                p_neu = s.get("neutral", 0.0)
                max_val = max(p_pos, p_neg, p_neu)
                if max_val == p_pos:
                    lbl = 1
                elif max_val == p_neg:
                    lbl = -1
                else:
                    lbl = 0

                # Create hyperlink for source name by appending fragment identifier
                source_name = article.get("source") or "Link"
                article_url = article.get("link") or "#"
                source_link = f"{article_url}#{source_name}"

                table_data.append(
                    {
                        "Publish Date": article["published_at"][:10],
                        "Headline": article["title"],
                        "Source": source_link,
                        "Topic 🏷️": article.get("topic", "—"),
                        "Topic Weight": article.get("topic_weight", 1.0),
                        "Raw Score": round(s["score"], 4),
                        "Weighted Score ⚡": round(
                            article.get("weighted_score", s["score"]), 4
                        ),
                        "Sentiment Label": lbl,
                    }
                )

            table_df = pd.DataFrame(table_data)
            st.dataframe(
                table_df,
                column_config={
                    "Source": st.column_config.LinkColumn(
                        "Source", display_text=r"#([^#]+)$"
                    )
                },
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.info("No news articles stored for this period.")
