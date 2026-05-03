# =============================================================================
# MACROECONOMIC DATA SCRAPER MODULE
# =============================================================================

"""
Macroeconomic Data Scraper module for retrieving economic indicators from the Federal Reserve Economic Data (FRED) API.

This module provides functionality to fetch, process, and store macroeconomic time series data 
for use in quantitative analysis and modeling pipelines.
"""

# =============================================================================
# Imports & Configuration
# =============================================================================

import pandas as pd
from typing import Dict, Tuple
from fredapi import Fred

# Extend module search path to support project root imports when module is executed from nested directory structure
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))

from utils.setup_utils import load_config, setup_logger


# =============================================================================
# MacroDataScraper Class
# =============================================================================

class MacroDataScraper:
    """
    Scrape and manage macroeconomic indicator data from the FRED API.
    
    This class handles authentication, data retrieval, error handling, and storage 
    for multiple economic time series with configurable frequency settings.
    
    Args:
        config_path: Path to the YAML/JSON configuration file containing API credentials 
            and data source mappings.
    
    Note:
        Requires valid FRED API key and internet connectivity. Install fredapi 
        dependency via 'pip install fredapi' before instantiation.
    """
    
    def __init__(self, config_path: str):
        """
        Initialize scraper instance with configuration settings.
        
        Args:
            config_path: Path to the configuration file containing FRED API credentials 
                and indicator mappings.
        """
        self.config = load_config(config_path)
        self.fred_map = self.config['macro_data']['indicators']
        self.start_date = self.config['macro_data']['start_date']
        self.end_date = self.config['macro_data']['end_date']
        self.fred_api_key = self.config['macro_data']['fred_api_key']
        
        # TODO: Refactor path resolution using pathlib.Path for improved readability and cross-platform compatibility
        main_dir_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
        self.raw_macro_data_path = os.path.join(main_dir_path, self.config['storage']['raw']['macro_data_path'])

        # Configure file-based logging with rotating handler to enable persistent audit trails for macro data operations
        log_path = os.path.join(main_dir_path, self.config['storage']['logs_dir'], 'macro_data.log')
        self.logger = setup_logger(__name__, log_path)
        
        # Initialize FRED client with deferred import handling to provide clear dependency error messages rather than cryptic ImportError
        try:
            self.fred = Fred(api_key=self.fred_api_key)
        except ImportError:
            self.logger.error("fredapi not installed. Please install it using 'pip install fredapi'")
            self.fred = None
    
    
    def scrape_macro_data(self) -> Tuple[pd.DataFrame, Dict]:
        """
        Retrieve macroeconomic time series data from the FRED API.
        
        Iterates through configured indicator series, fetches historical data within 
        the specified date range, and aggregates results into a unified DataFrame.
        
        Returns:
            Tuple containing:
                - DataFrame: Macroeconomic data indexed by date with series IDs as columns.
                - Dict: Metadata including successful/failed series lists and retrieval statistics.
        
        Note:
            Individual series failures do not halt execution; failed series are logged 
            and excluded from the final DataFrame. Empty DataFrame returned if all series fail.
        """
        if self.fred is None:
            self.logger.error("FRED API not available. Cannot scrape macroeconomic data.")
            return pd.DataFrame(), {"error": "FRED API not available"}
        
        # Log retrieval attempt with series identifiers and date range to establish audit trail for debugging and compliance
        self.logger.info(f"Retrieving FRED data for series: {list(self.fred_map.keys())} from {self.start_date} to {self.end_date}...")
        
        # Track retrieval outcomes to enable partial success handling and targeted debugging of failed series
        macro_data_list = []
        successful_series = []
        failed_series = []
        
        for series_id, frequency in self.fred_map.items():
            try:
                # Specify frequency parameter to ensure temporal alignment with analysis requirements for each economic indicator
                series_data = self.fred.get_series(series_id, start_date=self.start_date, end_date=self.end_date, frequency=frequency)
                
                # Convert series to DataFrame to standardize structure for reliable batch concatenation with heterogeneous series
                series_df = pd.DataFrame(series_data, columns=[series_id])
                
                # Accumulate DataFrames for single concatenation operation to minimize memory allocation overhead
                macro_data_list.append(series_df)
                
                successful_series.append(series_id)
                self.logger.info(f"Successfully retrieved FRED series: {series_id} with {len(series_data)} observations")
                
            except Exception as e:
                # Log individual series failures without interrupting retrieval of remaining indicators to maximize data completeness
                self.logger.error(f"Could not retrieve FRED series {series_id}: {e}")
                failed_series.append(series_id)
        
        if not macro_data_list:
            self.logger.error("No macroeconomic data was successfully retrieved.")
            return pd.DataFrame(), {"successful_series": successful_series, "failed_series": failed_series}
        
        # Concatenate all series in single operation to reduce memory overhead versus iterative merging approaches
        macro_data = pd.concat(macro_data_list, axis=1)
        
        # Convert index to datetime64 dtype to enable reliable time-based slicing, resampling, and alignment operations
        macro_data.index = pd.to_datetime(macro_data.index)
        
        self.logger.info(f"Retrieved macroeconomic data with shape: {macro_data.shape}")
        
        metadata = {
            "successful_series": successful_series,
            "failed_series": failed_series,
            "date_range": {"start": self.start_date, "end": self.end_date},
            "shape": macro_data.shape
        }
        
        return macro_data, metadata
    

    def save_raw_data(self, data: pd.DataFrame) -> str:
        """
        Persist raw macroeconomic data to CSV storage.
        
        Args:
            data: DataFrame containing macroeconomic time series to be saved.
            
        Returns:
            str: Absolute file path where the data was saved.
        
        Note:
            Overwrites existing file at the configured path without backup. 
            Ensure directory exists before calling this method.
        """

        data.to_csv(self.raw_macro_data_path)
        self.logger.info(f"Saved macroeconomic data to {self.raw_macro_data_path}")
        
        return self.raw_macro_data_path
    

    def run_scraping_pipeline(self) -> str:
        """
        Execute the end-to-end macroeconomic data scraping workflow.
        
        Orchestrates data retrieval, error handling, and persistence in a single 
        method call for pipeline integration.
        
        Returns:
            str: Path to the saved CSV file if successful, empty string if pipeline fails.
        
        Note:
            Pipeline fails silently (returns empty string) if no data is retrieved; 
            check logs for detailed error information.
        """
        self.logger.info("Starting macroeconomic data scraping pipeline")
        
        # Execute core data retrieval logic with comprehensive error handling to ensure pipeline resilience
        macro_data, metadata = self.scrape_macro_data()
        
        if macro_data.empty:
            self.logger.error("Macroeconomic data scraping pipeline failed - no data retrieved")
            return ""
        
        # Persist retrieved data to configured storage location to enable downstream processing and reproducibility
        output_path = self.save_raw_data(macro_data)
        
        self.logger.info(f"Macroeconomic data scraping pipeline completed. Output saved to: {output_path}")
        return output_path