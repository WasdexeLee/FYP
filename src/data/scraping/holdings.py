# =============================================================================
# Holdings Scraper Module
# =============================================================================
"""
ETF Holdings Data Collection Module.

This module provides functionality to scrape and store ETF holdings data from 
the Alpha Vantage API. It fetches top holdings for configured ETFs and persists 
them in JSONL format for downstream processing.

The scraper implements rate limiting to respect API constraints and includes 
comprehensive logging for monitoring and debugging purposes.
"""

# =============================================================================
# Imports & Configuration
# =============================================================================
import requests
import time
import json

import os, sys
# Extend Python path to enable imports from project root directory
# Required when module is executed from nested subdirectory structure
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))

from utils.setup_utils import load_config, setup_logger


# =============================================================================
# HoldingsScraper Class
# =============================================================================
class HoldingsScraper:
    """
    Scrape and persist ETF holdings data from Alpha Vantage API.
    
    This class manages the complete workflow for retrieving ETF constituent 
    data, including configuration loading, API communication, error handling, 
    and file I/O operations. Holdings are stored in JSONL format to enable 
    efficient streaming and incremental processing.
    
    Attributes:
        config: Loaded configuration dictionary containing API keys and paths.
        etf_tickers: List of ETF symbols to scrape holdings for.
        alpha_vantage_api_key: API key for authenticating Alpha Vantage requests.
        raw_holdings_dir_path: Filesystem path for storing raw holdings data.
        logger: Configured logger instance for this module.
    """
    
    def __init__(self, config_path: str):
        """
        Initialize the HoldingsScraper with configuration settings.
        
        Args:
            config_path: Absolute or relative path to the YAML/JSON configuration 
                file containing API credentials and storage paths.
        
        Note:
            The logger is configured to write to a dedicated log file in the 
            configured logs directory. Ensure the directory exists before 
            instantiation.
        """
        self.config = load_config(config_path)
        self.etf_tickers = self.config['etf_data']['etf_tickers']
        self.alpha_vantage_api_key = self.config['financial_news']['alpha_vantage_api_key']

        # Resolve project root to construct absolute paths for reliable file operations
        # Independent of current working directory at runtime
        main_dir_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
        
        # Construct absolute output path from configured relative directory
        # Ensures consistent file locations across different execution contexts
        self.raw_holdings_dir_path = os.path.join(main_dir_path, self.config['storage']['raw']['holdings_dir'])

        # Configure dedicated log file for ETF scraping events
        # Centralizes monitoring and debugging output for this module
        log_path = os.path.join(main_dir_path, self.config['storage']['logs_dir'], 'holdings.log')
        self.logger = setup_logger(__name__, log_path)


    def fetch_holdings(self) -> None:
        """
        Fetch and persist holdings data for all configured ETFs.
        
        Iterates through each ETF symbol in the configuration, requests holdings 
        data from Alpha Vantage, and writes results to individual JSONL files. 
        Implements fixed delay between requests to respect API rate limits.
        
        Note:
            - Files are opened in append mode to support incremental runs
            - A 0.5 second delay between requests prevents rate limit errors
            - Exceptions are logged but do not halt processing of remaining ETFs
        """
        self.logger.info(f"Fetching holdings for ETFs: {self.etf_tickers}")

        for etf_symbol in self.etf_tickers:
            try:
                url = f"https://www.alphavantage.co/query?function=ETF_PROFILE&symbol={etf_symbol}&apikey={self.alpha_vantage_api_key}"
                response = requests.get(url=url, timeout=30)
                
                if response.status_code == 200:
                    data = response.json()
                    
                    # Alpha Vantage may return successful responses with empty holdings
                    # Validate presence of holdings key before processing to avoid errors
                    if 'holdings' in data:
                        holdings = data['holdings']

                        # Open file in append mode to preserve data from previous pipeline runs
                        # Enables incremental data collection without overwriting existing records
                        file_handle = open(os.path.join(self.raw_holdings_dir_path, etf_symbol + ".jsonl"), 'a', encoding='utf-8')

                        # Extract and serialize relevant holding fields for storage
                        # JSONL format enables efficient line-by-line streaming in downstream processes
                        for holding in holdings:
                            record = {
                                "symbol": holding.get('symbol'),
                                "description": holding.get('description'),
                                "weight": holding.get('weight'),
                            }

                            # Write each holding as a single-line JSON object for streaming compatibility
                            file_handle.write(json.dumps(record, ensure_ascii=False) + '\n')
                            
                        # Release file handle to prevent resource leaks before next iteration
                        file_handle.close()

                        self.logger.info(f"{etf_symbol}: Found {len(holdings)} holdings.")
                    else:
                        self.logger.warning(f"{etf_symbol}: No holdings data available in response.")
                        
                else:
                    self.logger.warning(f"{etf_symbol}: No holdings data available. Status code: {response.status_code}")

                # Fixed delay to comply with Alpha Vantage free tier rate limits (5 requests/minute)
                # Provides safety buffer below the theoretical maximum request frequency
                time.sleep(0.5) 

            except Exception as e:
                # Log unexpected errors but continue processing remaining ETFs
                # Prevents single failure from stopping entire pipeline
                self.logger.error(f"Error fetching {etf_symbol}: {e}")

        return 
    
    
    def run_scraping_pipeline(self) -> str:
        """
        Execute the complete ETF holdings data collection workflow.
        
        Orchestrates the end-to-end scraping process: initializes logging, 
        triggers holdings fetch for all configured ETFs, and returns the 
        output directory path for downstream consumers.
        
        Returns:
            Absolute filesystem path to the directory containing scraped 
            holdings data files.
        
        Note:
            This method is designed to be idempotent—subsequent runs will 
            append to existing files rather than overwrite them.
        """
        self.logger.info("Starting ETF holdings scraping pipeline")
        
        # Delegate to fetch_holdings for per-ETF processing logic
        self.fetch_holdings()
        
        self.logger.info(f"ETF holdings scraping pipeline completed. Output saved to: {self.raw_holdings_dir_path}")
        
        return self.raw_holdings_dir_path