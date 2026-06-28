import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import sys

# Ensure root is in system path for imports
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backend.database.db_manager import DatabaseManager  # noqa: E402
from src.backend.analytics.correlation_analyzer import CorrelationAnalyzer  # noqa: E402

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


# Cache database connection
@st.cache_resource
def get_db_manager() -> DatabaseManager:
    # Use the verification database which has the downloaded verification data
    db_file = Path("data/verify_sentiment.db")
    if not db_file.exists():
        # Fallback to default
        db_file = Path("data/market_sentiment.db")
    return DatabaseManager(db_path=str(db_file))


db_manager = get_db_manager()

st.title("📈 Stock Market Sentiment & Correlation Dashboard")
st.markdown(
    "Analyze how financial news sentiments correlate with future price movements."
)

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
    tickers = ["AAPL", "^NSEI"]  # Fallbacks

# Sidebar Inputs
st.sidebar.header("📊 Filter Controls")
selected_ticker = st.sidebar.selectbox("Select Asset Ticker", tickers)

# Date Picker (Default to last 6 months)
start_date = st.sidebar.date_input("Start Date", pd.to_datetime("2026-01-01"))
end_date = st.sidebar.date_input("End Date", pd.to_datetime("2026-06-28"))

# Load data based on selection
start_str = start_date.strftime("%Y-%m-%d")
end_str = end_date.strftime("%Y-%m-%d")

price_df = db_manager.get_prices(selected_ticker, start_str, end_str)
news_list = db_manager.get_news_sentiment(selected_ticker, start_str, end_str)

if price_df.empty:
    st.warning(
        f"No stock price data found for {selected_ticker} in "
        f"the selected range ({start_str} to {end_str})."
    )
else:
    # Compute Daily Sentiment Metrics
    daily_sent_df = pd.DataFrame()
    if news_list:
        sentiment_records = []
        for article in news_list:
            pub_date = article["published_at"][:10]  # YYYY-MM-DD
            sentiment_records.append(
                {"date": pub_date, "score": article["sentiment"]["score"]}
            )
        news_df = pd.DataFrame(sentiment_records)
        daily_sent_df = (
            news_df.groupby("date")["score"]
            .agg(mean_score="mean", article_count="count")
            .reset_index()
        )

    # Load correlation metrics
    analyzer = CorrelationAnalyzer(db_manager)
    metrics = analyzer.compute_correlation(selected_ticker, start_str, end_str)

    # Layout: KPIs Section
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Trading Days", len(price_df))
    with col2:
        st.metric("Stored News Days", metrics["merged_news_days"])
    with col3:
        # Display color-coded correlation
        t1_val = metrics["pearson_t_plus_1"]
        st.metric(
            "Pearson Correlation (T+1 Return)",
            f"{t1_val:.4f}",
            delta=(
                "Positive Correlation"
                if t1_val > 0.05
                else "Negative Correlation" if t1_val < -0.05 else "No Correlation"
            ),
            delta_color="normal" if abs(t1_val) > 0.05 else "off",
        )
    with col4:
        t5_val = metrics["pearson_t_plus_5"]
        st.metric(
            "Pearson Correlation (T+5 Return)",
            f"{t5_val:.4f}",
            delta=(
                "Positive Correlation"
                if t5_val > 0.05
                else "Negative Correlation" if t5_val < -0.05 else "No Correlation"
            ),
            delta_color="normal" if abs(t5_val) > 0.05 else "off",
        )

    st.markdown("---")

    # Layout: Chart & Details Table
    st.subheader("📈 Time-Series Visualizer")

    if not daily_sent_df.empty:
        # Align date columns
        price_df["date"] = price_df["date"].astype(str)
        daily_sent_df["date"] = daily_sent_df["date"].astype(str)
        chart_df = pd.merge(price_df, daily_sent_df, on="date", how="left")

        # Plotly Dual-Axis Chart
        fig = make_subplots(specs=[[{"secondary_y": True}]])

        # Add Candlestick Chart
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

        # Add Sentiment Bar Chart (filled green/red)
        chart_df["color"] = chart_df["mean_score"].apply(
            lambda x: "#4caf50" if x >= 0 else "#f44336"
        )

        fig.add_trace(
            go.Bar(
                x=chart_df["date"],
                y=chart_df["mean_score"],
                name="Mean News Sentiment",
                marker_color=chart_df["color"],
                opacity=0.6,
            ),
            secondary_y=True,
        )

        # Styling Layout
        fig.update_layout(
            title_text=f"{selected_ticker} Price vs. Daily News Sentiment",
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
            title_text="Sentiment Score [-1, +1]", secondary_y=True, showgrid=False
        )

        st.plotly_chart(fig, use_container_width=True)
    else:
        # Just plot prices if there's no news sentiment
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
            title_text=f"{selected_ticker} Price Chart (No Sentiment Data Available)",
            template="plotly_dark",
            paper_bgcolor="#111217",
            plot_bgcolor="#111217",
            xaxis_rangeslider_visible=False,
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Table of Articles
    st.subheader("📰 Recent Articles & Headline Scores")
    if news_list:
        table_data = []
        for article in news_list:
            s = article["sentiment"]
            table_data.append(
                {
                    "Publish Date": article["published_at"],
                    "Headline": article["title"],
                    "Source": article["source"],
                    "Sentiment Score": round(s["score"], 4),
                    "Pos Prob": round(s["positive"], 2),
                    "Neg Prob": round(s["negative"], 2),
                    "Neu Prob": round(s["neutral"], 2),
                    "URL": article["link"],
                }
            )

        table_df = pd.DataFrame(table_data)
        st.dataframe(
            table_df,
            column_config={"URL": st.column_config.LinkColumn("News Link")},
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No news articles stored for this period.")
