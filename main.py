import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional
import yfinance as yf

from src.config import load_config, update_config


def interactive_ticker_search() -> str:
    """
    Interactively prompts the user to search for a company name,
    queries Yahoo Finance, and returns the selected ticker symbol.
    """
    while True:
        company_name = input("Enter company name to search for ticker: ").strip()
        if not company_name:
            print("Company name cannot be empty. Please try again.")
            continue

        print(f"Searching Yahoo Finance for '{company_name}'...")
        try:
            # 1. Search for the exact query
            results = yf.Search(company_name).quotes or []

            # 2. If it's a single word/abbreviation, try suffixing with .NS (NSE)
            # and .BO (BSE) to fetch Indian stock listings that might be overshadowed
            if " " not in company_name and "." not in company_name:
                for suffix in [".NS", ".BO"]:
                    try:
                        suffix_results = yf.Search(f"{company_name}{suffix}").quotes
                        if suffix_results:
                            results.extend(suffix_results)
                    except Exception:
                        pass

            if not results:
                print(
                    f"No symbols found for '{company_name}'. Please try another search term."
                )
                continue

            # Filter unique symbols while maintaining order
            seen_symbols = set()
            valid_quotes = []
            for q in results:
                symbol = q.get("symbol")
                if symbol and symbol not in seen_symbols:
                    seen_symbols.add(symbol)
                    valid_quotes.append(q)

            if not valid_quotes:
                print(
                    f"No valid stock symbols found for '{company_name}'. Please try again."
                )
                continue

            print(f"\nFound symbols matching '{company_name}':")
            for idx, q in enumerate(valid_quotes, 1):
                name = q.get("longname") or q.get("shortname") or "Unknown Company"
                exch = (
                    q.get("exchDisp") or q.get("exchange") or "Unknown Exchange"
                )
                symbol = q.get("symbol")
                print(f"{idx}. {symbol} ({name} - {exch})")

            selection = input(
                f"Select a number to choose the stock (1-{len(valid_quotes)}) or press Enter to search again: "
            ).strip()

            if not selection:
                continue

            try:
                sel_idx = int(selection) - 1
                if 0 <= sel_idx < len(valid_quotes):
                    selected_ticker = valid_quotes[sel_idx]["symbol"]
                    print(f"Selected stock ticker: {selected_ticker}\n")
                    return selected_ticker
                else:
                    print(
                        f"Invalid selection number. Please choose between 1 and {len(valid_quotes)}."
                    )
            except ValueError:
                print("Invalid input. Please enter a valid number.")

        except Exception as e:
            print(f"Ticker search failed: {e}. Please try again.")


def prompt_for_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Interactively prompts the user for configuration options,
    showing defaults from config, and updates config.json.
    """
    print("\n=== Interactive Configuration Setup ===")

    # 1. Search and Select Stock Symbol
    ticker = interactive_ticker_search()

    # 2. Start Date
    default_start = config.get("start_date", "2026-01-01")
    start_date = input(
        f"Enter start date (YYYY-MM-DD) [default: {default_start}]: "
    ).strip()
    if not start_date:
        start_date = default_start

    # 3. End Date
    default_end = config.get("end_date", "2026-06-28")
    end_date = input(
        f"Enter end date (YYYY-MM-DD) [default: {default_end}]: "
    ).strip()
    if not end_date:
        end_date = default_end

    # 4. News Limit
    default_limit = config.get("news_limit_per_day", 5)
    limit_input = input(
        f"Enter news limit per day [default: {default_limit}]: "
    ).strip()
    if limit_input:
        try:
            news_limit = int(limit_input)
        except ValueError:
            print(f"Invalid number. Using default: {default_limit}")
            news_limit = default_limit
    else:
        news_limit = default_limit

    # 5. Sentiment Model
    default_model = config.get("sentiment_model", "distilroberta")
    model_input = (
        input(
            f"Enter active sentiment model (finbert / distilroberta) [default: {default_model}]: "
        )
        .strip()
        .lower()
    )
    if model_input in ["finbert", "distilroberta"]:
        sentiment_model = model_input
    else:
        if model_input:
            print(f"Invalid model name. Using default: {default_model}")
        sentiment_model = default_model

    # 6. Database Path
    default_db = config.get("db_path", "data/verify_sentiment.db")
    db_path = input(
        f"Enter SQLite database path [default: {default_db}]: "
    ).strip()
    if not db_path:
        db_path = default_db

    # Create new configuration dictionary
    user_config = {
        "ticker": ticker,
        "start_date": start_date,
        "end_date": end_date,
        "news_limit_per_day": news_limit,
        "sentiment_model": sentiment_model,
        "db_path": db_path,
        # Keep tickers and models intact
        "tickers": list(set(config.get("tickers", []) + [ticker])),
        "models": config.get("models", {}),
    }

    # Save to config.json
    update_config(user_config)
    print("Configuration saved successfully to config.json.\n")
    return user_config


def run_pipeline(mode: Optional[str]) -> None:
    """Runs the data ingestion and correlation verification pipeline."""
    config = load_config()

    if mode != "config":
        # Interactive mode: prompt the user and save config
        config = prompt_for_config(config)
    else:
        print(
            "Bypassing interactive prompts. Using configurations from config.json..."
        )
        print(f"Active Ticker: {config.get('ticker')}")
        print(
            f"Date Range: {config.get('start_date')} to {config.get('end_date')}"
        )
        print(f"Sentiment Model: {config.get('sentiment_model')}")
        print(f"Database Path: {config.get('db_path')}\n")

    from src.ingestion.pipeline_verify import main as verify_main

    verify_main()


def run_backfill(
    mode: Optional[str], default_ticker: str, default_days: int, default_db: str
) -> None:
    """Runs news sentiment historical backfill."""
    config = load_config()

    if mode != "config":
        # Interactive mode: prompt the user and save config
        config = prompt_for_config(config)
        ticker = config.get("ticker", default_ticker)
        db_path = config.get("db_path", default_db)

        # Also ask user for number of days to backfill
        days_input = input(
            f"Enter number of trading days to backfill [default: {default_days}]: "
        ).strip()
        if days_input:
            try:
                days = int(days_input)
            except ValueError:
                print(f"Invalid input. Using default: {default_days}")
                days = default_days
        else:
            days = default_days
    else:
        print(
            "Bypassing interactive prompts. Using configurations from config.json..."
        )
        ticker = config.get("ticker", default_ticker)
        db_path = config.get("db_path", default_db)
        days = default_days

    print(
        f"Running news backfill for {ticker} (last {days} days) in {db_path}..."
    )
    from src.ingestion.backfill_news import backfill

    backfill(ticker, days, db_path)


def run_dashboard() -> None:
    """Launches the Streamlit dashboard app."""
    print("Launching Streamlit dashboard...")
    dashboard_path = (
        Path(__file__).resolve().parent / "src" / "frontend" / "dashboard.py"
    )

    # Resolve the streamlit binary relative to active python interpreter
    venv_bin_dir = Path(sys.executable).parent
    streamlit_path = venv_bin_dir / "streamlit.exe"

    if not streamlit_path.exists():
        # Fallback to system path command if executable isn't in venv Scripts/
        streamlit_cmd = "streamlit"
    else:
        streamlit_cmd = str(streamlit_path)

    try:
        subprocess.run([streamlit_cmd, "run", str(dashboard_path)], check=True)
    except KeyboardInterrupt:
        print("\nDashboard stopped.")
    except Exception as e:
        print(f"Failed to launch dashboard: {e}")
        print(
            f"You can launch it manually by running: streamlit run {dashboard_path}"
        )


def main() -> None:
    config = load_config()

    parser = argparse.ArgumentParser(
        description="Unified CLI Entry Point for Market Sentiment Analysis."
    )
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # subcommand: run-pipeline
    pipeline_parser = subparsers.add_parser(
        "run-pipeline",
        help="Run data ingestion, sentiment scoring, and correlation pipeline",
    )
    pipeline_parser.add_argument(
        "mode",
        nargs="?",
        choices=["config"],
        help="Bypass interactive prompts and use config.json settings directly",
    )

    # subcommand: backfill
    backfill_parser = subparsers.add_parser(
        "backfill", help="Backfill historical news and sentiments"
    )
    backfill_parser.add_argument(
        "mode",
        nargs="?",
        choices=["config"],
        help="Bypass interactive prompts and use config.json settings directly",
    )
    backfill_parser.add_argument(
        "--ticker",
        type=str,
        default=config.get("ticker", "^NSEI"),
        help=f"Stock ticker (default: {config.get('ticker', '^NSEI')})",
    )
    backfill_parser.add_argument(
        "--days",
        type=int,
        default=30,
        help="Number of trading days to backfill (default: 30)",
    )
    backfill_parser.add_argument(
        "--db",
        type=str,
        default=config.get("db_path", "data/verify_sentiment.db"),
        help=f"SQLite database file (default: {config.get('db_path')})",
    )

    # subcommand: dashboard
    subparsers.add_parser(
        "dashboard", help="Start the Streamlit visualization dashboard"
    )

    args = parser.parse_args()

    if args.command == "run-pipeline":
        run_pipeline(args.mode)
    elif args.command == "backfill":
        run_backfill(args.mode, args.ticker, args.days, args.db)
    elif args.command == "dashboard":
        run_dashboard()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
