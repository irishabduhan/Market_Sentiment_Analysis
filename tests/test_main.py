from unittest.mock import patch

import main


@patch("main.load_config")
@patch("main.prompt_for_config")
@patch("src.ingestion.pipeline_verify.main")
def test_run_pipeline_interactive_mode(
    mock_verify_main, mock_prompt_for_config, mock_load_config
):
    # Setup mocks
    mock_load_config.return_value = {"ticker": "AAPL"}
    mock_prompt_for_config.return_value = {"ticker": "MSFT"}

    # Run with mode=None (interactive mode)
    main.run_pipeline(mode=None)

    # Verify prompt_for_config was called, and pipeline verify was called
    mock_prompt_for_config.assert_called_once_with({"ticker": "AAPL"})
    mock_verify_main.assert_called_once()


@patch("main.load_config")
@patch("main.prompt_for_config")
@patch("src.ingestion.pipeline_verify.main")
def test_run_pipeline_config_mode(
    mock_verify_main, mock_prompt_for_config, mock_load_config
):
    # Setup mocks
    mock_load_config.return_value = {"ticker": "AAPL"}

    # Run with mode="config" (bypass mode)
    main.run_pipeline(mode="config")

    # Verify prompt_for_config was NOT called, but pipeline verify WAS called
    mock_prompt_for_config.assert_not_called()
    mock_verify_main.assert_called_once()


@patch("main.load_config")
@patch("main.prompt_for_config")
@patch("src.ingestion.backfill_news.backfill")
def test_run_backfill_config_mode(
    mock_backfill, mock_prompt_for_config, mock_load_config
):
    # Setup mocks
    mock_load_config.return_value = {"ticker": "TSLA", "db_path": "test.db"}

    # Run backfill with mode="config" (bypass mode)
    main.run_backfill(
        mode="config",
        default_ticker="TSLA",
        default_days=10,
        default_db="test.db",
    )

    # Verify prompt_for_config was NOT called, but backfill WAS called
    mock_prompt_for_config.assert_not_called()
    mock_backfill.assert_called_once_with("TSLA", 10, "test.db")
