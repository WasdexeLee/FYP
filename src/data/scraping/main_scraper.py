"""
Main Scraper Pipeline Coordinator.

This module orchestrates the execution of specialized data scraping and processing pipelines
via a command-line interface. It manages argument parsing, conditional pipeline execution,
and consolidated output reporting for ETF, macroeconomic, financial news, holdings, archival,
and data conversion tasks.
"""

# =============================================================================
# Imports & Configuration
# =============================================================================

import argparse
import os

from etf_data import ETFDataScraper
from macro_data import MacroDataScraper
from financial_news import FinancialNewsScraper
from holdings import HoldingsScraper
from data_archiver import DataArchiver
from parquet_parser import ParquetParser  


def main():
    """
    Execute the scraping and processing pipeline based on command-line arguments.

    Parses user-provided flags to conditionally instantiate and run specific data pipeline
    components. Collects output file paths upon successful execution and reports final status.

    Args:
        None: Arguments are parsed directly from the command line.

    Returns:
        None: Program terminates upon completion or error.

    Note: Exits with a non-zero status code if all requested operations fail or yield no data.
    """
    parser = argparse.ArgumentParser(description='Run the data scraping pipeline')
    parser.add_argument('--config', '-c', type=str, required=True,
                        help='Path to the configuration file')
    parser.add_argument('--etf', action='store_true',
                        help='Scrape ETF data')
    parser.add_argument('--macro', action='store_true',
                        help='Scrape macroeconomic data')
    parser.add_argument('--news', action='store_true',
                        help='Scrape financial news data')
    parser.add_argument('--holdings', action='store_true',
                        help='Scrape holdings for ETF')
    parser.add_argument('--archival', action='store_true',
                        help='Archive data scraped and processed')
    parser.add_argument('--parquet', action='store_true',
                        help='Parse parquet to JSONL')
    parser.add_argument('--source-file', type=str,
                        help='Source parquet file path (required when --parquet is used)')
    parser.add_argument('--save-file', type=str,
                        help='Save file path for parsed data (required when --parquet is used)')
    
    args = parser.parse_args()
    
    # Prevent silent execution by requiring at least one operational flag
    if not (args.etf or args.macro or args.news or args.holdings or args.parquet or args.archival):
        parser.error("At least one of --etf, --macro, --news, --holdings, --archival, or --parquet must be specified")
    
    # Enforce dependency between the parquet flag and its required file path arguments
    if args.parquet:
        if not args.source_file or not args.save_file:
            parser.error("--parquet requires both --source-file and --save-file to be specified")
    
    # Collect output paths from successfully executed pipeline components
    outputs = []
    
    # Resolve configuration path relative to the current working directory to ensure consistent file access
    abs_config_path = os.path.join(os.path.abspath('.'), args.config)

    # =============================================================================
    # Conditional Pipeline Execution
    # =============================================================================

    # Execute ETF data scraping if explicitly requested
    if args.etf:
        scraper = ETFDataScraper(config_path=abs_config_path)
        output = scraper.run_scraping_pipeline()
        if output:
            outputs.append(output)
        else:
            print("ETF scraping failed or no data was retrieved.")
    
    # Execute macroeconomic data scraping if explicitly requested
    if args.macro:
        scraper = MacroDataScraper(config_path=abs_config_path)
        output = scraper.run_scraping_pipeline()
        if output:
            outputs.append(output)
        else:
            print("Macroeconomic data scraping failed or no data was retrieved.")
    
    # Execute financial news scraping if explicitly requested
    if args.news:
        scraper = FinancialNewsScraper(config_path=abs_config_path)
        output = scraper.run_scraping_pipeline()
        if output:
            outputs.append(output)
        else:
            print("Financial news scraping failed or no data was retrieved.")
   
    # Execute ETF holdings scraping if explicitly requested
    if args.holdings:
        scraper = HoldingsScraper(config_path=abs_config_path)
        output = scraper.run_scraping_pipeline()
        if output:
            outputs.append(output)
        else:
            print("Holdings scraping failed or no data was retrieved.")
    
    # Execute data archival process if explicitly requested
    if args.archival:
        scraper = DataArchiver(config_path=abs_config_path)
        output = scraper.run_archival_pipeline()
        if output:
            outputs.append(output)
        else:
            print("Data archival failed.")
      
    # Execute parquet parsing if explicitly requested
    if args.parquet:
        scraper = ParquetParser(config_path=abs_config_path, source_file=args.source_file, save_file=args.save_file)
        output = scraper.run_parsing_pipeline()

        if output:
            outputs.append(output)
        else:
            print(f"Parquet parsing failed.")

    # Print consolidated results and exit with failure status if no pipelines produced output
    if outputs:
        print("Scraping completed successfully!")
        for output in outputs:
            print(f"Data saved to: {output}")
    else:
        print("All scraping operations failed or no data was retrieved.")
        exit(1)

if __name__ == "__main__":
    main()