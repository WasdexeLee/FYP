# =============================================================================
# Imports & Configuration
# =============================================================================
"""
ETF and Stock Data Scraper module for retrieving financial market data.

This module provides functionality to scrape ETF and individual stock price data
from Yahoo Finance using the yfinance library. It handles data retrieval,
column normalization, error logging, and persistent storage of raw market data.

The scraper is configured via external configuration files and supports
batch processing of multiple ticker symbols with comprehensive error handling
and progress logging.
"""

# Standard library imports
import os
import sys
from typing import Dict, Tuple

# Third-party imports
import pandas as pd
import yfinance as yf

# Extend Python path to support consistent imports regardless of execution context.
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))

# Local application imports
from utils.setup_utils import load_config, setup_logger


# =============================================================================
# ETFDataScraper Class Definition
# =============================================================================
class ETFDataScraper:
    """
    Scrapes and processes ETF and stock market data from Yahoo Finance.
    
    This class encapsulates the logic for retrieving historical price data
    for multiple ticker symbols, normalizing column names to avoid conflicts,
    and persisting raw data to disk. It integrates with the application's
    configuration and logging systems for consistent behavior across modules.
    
    Attributes:
        config: Loaded configuration dictionary containing scraper settings.
        etf_tickers: List of ticker symbols to retrieve data for.
        start_date: Start date for historical data retrieval.
        end_date: End date for historical data retrieval.
        interval: Data granularity interval (for example, '1d', '1h').
        raw_etf_data_path: Filesystem path for saving raw CSV output.
        logger: Configured logger instance for this module.
    """
    
    def __init__(self, config_path: str):
        """
        Initialize the ETFDataScraper with application configuration.
        
        Args:
            config_path: Absolute or relative path to the JSON/YAML configuration file.
        
        Note:
            Directory paths are resolved relative to the project root to ensure
            consistent behavior regardless of the current working directory.
        """
        # Load configuration to externalize environment-specific settings.
        self.config = load_config(config_path)
        
        # Extract ETF-specific configuration parameters for easy access.
        self.etf_tickers = self.config['etf_data']['etf_tickers']
        self.start_date = self.config['etf_data']['start_date']
        self.end_date = self.config['etf_data']['end_date']
        self.interval = self.config['etf_data']['interval']

        # Resolve absolute path for raw data storage to ensure writes succeed regardless of cwd.
        main_dir_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
        self.raw_etf_data_path = os.path.join(main_dir_path, self.config['storage']['raw']['etf_data_path'])

        # Initialize logger with file output to maintain an audit trail for debugging and compliance.
        log_path = os.path.join(main_dir_path, self.config['storage']['logs_dir'], 'etf_data.log')
        self.logger = setup_logger(__name__, log_path)
        
    
    def scrape_etf_data(self) -> Tuple[pd.DataFrame, Dict]:
        """
        Retrieve historical market data for all configured ticker symbols.
        
        Iterates through the configured list of ETF/stock tickers, downloads
        historical price data from Yahoo Finance, and consolidates results into
        a single DataFrame with prefixed column names to prevent namespace collisions.
        
        Returns:
            Tuple containing:
                - pd.DataFrame: Combined market data indexed by date, with columns
                  formatted as '{ticker}_{metric}' (for example, 'SPY_Close', 'QQQ_Volume').
                - Dict: Metadata dictionary with successful/failed ticker lists,
                  date range, and final DataFrame shape for downstream validation.
        
        Note:
            Empty results for individual tickers are logged as warnings but do not
            halt processing. The method only returns an empty DataFrame if all
            ticker requests fail.
        """
        self.logger.info(f"Retrieving ETF data for {self.etf_tickers} from {self.start_date} to {self.end_date}...")
        
        # Track successfully retrieved data and failures separately for robust error reporting.
        etf_data_list = []
        failed_tickers = []
        
        for ticker in self.etf_tickers:
            self.logger.info(f"  Downloading data for {ticker}...")
            try:
                # Fetch historical data; yfinance may return varied column structures depending on input.
                ticker_data = yf.download(ticker, start=self.start_date, end=self.end_date, interval=self.interval)
                
                if ticker_data.empty:
                    self.logger.warning(f"    Warning: No ETF data found for {ticker} in the specified date range.")
                    failed_tickers.append(ticker)
                else:
                    # Flatten MultiIndex columns to single-level to ensure consistent downstream processing.
                    if isinstance(ticker_data.columns, pd.MultiIndex):
                        base_names = [col[0] for col in ticker_data.columns]
                    else:
                        base_names = ticker_data.columns.tolist()
                    
                    # Prefix columns with ticker to avoid conflicts when concatenating multiple symbols.
                    ticker_data.columns = [f"{ticker}_{base_name}" for base_name in base_names]
                    
                    etf_data_list.append(ticker_data)
                    self.logger.info(f"    Retrieved ETF data for {ticker} with shape: {ticker_data.shape}")
            except Exception as e:
                # Log errors without halting to allow partial success in batch operations.
                self.logger.error(f"    Error downloading data for {ticker}: {str(e)}")
                failed_tickers.append(ticker)
        
        # Return early if no data was retrieved to avoid downstream errors from empty inputs.
        if not etf_data_list:
            self.logger.error("No ETF data was successfully retrieved for any ticker.")
            return pd.DataFrame(), {"failed_tickers": failed_tickers}
        
        # Concatenate along columns; pandas aligns on datetime index automatically.
        etf_data = pd.concat(etf_data_list, axis=1)
        
        # Enforce datetime index to guarantee compatibility with time-series operations.
        etf_data.index = pd.to_datetime(etf_data.index)
        
        self.logger.info(f"Combined ETF data shape: {etf_data.shape}")
        
        # Package metadata to support pipeline monitoring, validation, and alerting.
        metadata = {
            "successful_tickers": [ticker for ticker in self.etf_tickers if ticker not in failed_tickers],
            "failed_tickers": failed_tickers,
            "date_range": {"start": self.start_date, "end": self.end_date},
            "shape": etf_data.shape
        }
        
        return etf_data, metadata
    

    def save_raw_data(self, data: pd.DataFrame) -> str:
        """
        Persist raw market data to CSV file for downstream processing.
        
        Args:
            data: DataFrame containing consolidated ETF/stock market data.
        
        Returns:
            str: Absolute filesystem path to the saved CSV file.
        
        Note:
            Uses default pandas CSV export settings. For large datasets or
            production environments, consider adding compression parameters
            or chunked writing to optimize I/O performance.
        """
        # Export to CSV preserving the datetime index for accurate temporal alignment on read.
        data.to_csv(self.raw_etf_data_path)
        self.logger.info(f"Saved ETF data to {self.raw_etf_data_path}")
        
        return self.raw_etf_data_path
    

    def run_scraping_pipeline(self) -> str:
        """
        Execute the complete end-to-end data retrieval and storage workflow.
        
        Orchestrates the scraping process by invoking data retrieval, validating
        results, and persisting output. Provides a single entry point for
        scheduled jobs or manual execution.
        
        Returns:
            str: Absolute path to saved CSV file on success, empty string on failure.
        
        Note:
            This method implements fail-fast behavior: if no data is retrieved,
            the pipeline terminates early and returns an empty string to signal
            failure to calling processes.
        """
        self.logger.info("Starting ETF data scraping pipeline")
        
        # Retrieve and consolidate market data for all configured tickers.
        etf_data, metadata = self.scrape_etf_data()
        
        # Prevent writing empty files that could mislead downstream consumers.
        if etf_data.empty:
            self.logger.error("ETF data scraping pipeline failed - no data retrieved")
            return ""
        
        # Persist validated data to the configured storage location for archival and analysis.
        output_path = self.save_raw_data(etf_data)
        
        self.logger.info(f"ETF data scraping pipeline completed. Output saved to: {output_path}")
        return output_path