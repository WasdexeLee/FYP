# =============================================================================
# Financial News Scraper Module
# =============================================================================
"""
Financial news scraping and processing module for ETF holdings analysis.

This module provides functionality to fetch, filter, and store financial news 
articles from the Financial Modeling Prep API. It includes language detection, 
duplicate prevention, and date-range filtering to ensure high-quality, 
English-language news data for downstream analysis.

Key features:
- Paginated API fetching with rate limiting
- Text quality filtering (language, length, character validation)
- Duplicate detection using sliding window
- Streaming file I/O for memory efficiency
- Comprehensive logging for monitoring and debugging
"""

# =============================================================================
# Imports & Configuration
# =============================================================================

import requests
import time
from datetime import datetime, timedelta
import json
import re
from collections import deque
import langdetect

# Local Modules 
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))

from utils.setup_utils import load_config, setup_logger


# =============================================================================
# FinancialNewsScraper Class Definition
# =============================================================================

class FinancialNewsScraper:
    """
    Scraper for financial news articles related to ETF holdings.
    
    This class interfaces with the Financial Modeling Prep API to retrieve 
    news articles, applies filtering criteria to ensure data quality, and 
    persists results to configurable storage paths.
    
    Attributes:
        config: Loaded configuration dictionary from JSON file.
        massive_api_key: API key for authenticating with Massive API.
        start_date: ISO format string for scraping start boundary.
        end_date: ISO format string for scraping end boundary.
        raw_news_data_path: Output path for concatenated news data.
        raw_news_pre_2024_data_path: Output path for pre-2024 filtered news.
        raw_news_post_2024_data_path: Output path for post-2024 filtered news.
        raw_news_p_full_data_path: Output path for unfiltered raw news data.
        logger: Configured logger instance for module-level logging.
    
    Note:
        All file paths are resolved relative to the project root directory 
        as defined in the configuration file.
    """
    
    def __init__(self, config_path: str):
        """
        Initialize scraper with configuration and logging setup.
        
        Args:
            config_path: Absolute or relative path to the JSON configuration file.
        
        Returns:
            None. Instance attributes are populated from configuration.
        
        Note:
            Directory paths are constructed using os.path for cross-platform 
            compatibility. Logger is configured to append to a dedicated log file.
        """
        self.config = load_config(config_path)
        self.massive_api_key = self.config['financial_news']['massive_api_key']
        self.start_date = self.config['financial_news']['start_date']
        self.end_date = self.config['financial_news']['end_date']

        # Navigate up four levels from current file to reach project root for consistent path resolution.
        main_dir_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
        
        # Resolve output paths relative to project root to ensure absolute path consistency across environments.
        self.raw_news_data_path = os.path.join(main_dir_path, self.config['storage']['raw']['news_data_path'])
        self.raw_news_pre_2024_data_path = os.path.join(main_dir_path, self.config['storage']['raw']['news_pre_2024_data_path'])
        self.raw_news_post_2024_data_path = os.path.join(main_dir_path, self.config['storage']['raw']['news_post_2024_data_path'])
        self.raw_news_p_full_data_path = os.path.join(main_dir_path, self.config['storage']['raw']['news_p_full_data_path'])

        # Configure logger with module-specific log file for isolated monitoring and debugging.
        log_path = os.path.join(main_dir_path, self.config['storage']['logs_dir'], 'financial_news.log')
        self.logger = setup_logger(__name__, log_path)
        

    def fetch_news(self):
        """
        Fetch and filter news articles from the Massive API endpoint.
        
        This method implements paginated fetching with rate limiting, applies 
        multiple filtering criteria to ensure data quality, and writes results 
        to configured output files using streaming I/O to minimize memory usage.
        
        Filtering criteria applied:
        - Non-empty description field required
        - ASCII-printable characters only (excludes binary/malformed text)
        - Must contain at least one alphabetic character
        - Language detection: English only (using langdetect library)
        - Minimum 15 words to exclude trivial content
        - Duplicate prevention using 5-item sliding window
        
        Returns:
            None. Results are written directly to file handles.
        
        Note:
            API requests include 15-second delay to respect rate limits. 
            File handles are opened in append mode to support incremental runs.
        """
        news_counter = 0
        
        self.logger.info(f"Fetching news from Massive")
        
        # Open output files in append mode to support incremental runs without data loss.
        full_file_handle = open(self.raw_news_p_full_data_path, 'a', encoding='utf-8') if self.raw_news_p_full_data_path else None
        processed_file_handle = open(self.raw_news_post_2024_data_path, 'a', encoding='utf-8') if self.raw_news_post_2024_data_path else None
        
        # Use fixed-size deque for O(1) duplicate detection with automatic memory management.
        previous_texts = deque(maxlen=5)
        
        # Initialize pagination cursor with configured start date in ISO format for API compatibility.
        current_start_time = self.start_date
        
        while True:
            try:
                # Construct paginated request URL using ascending order and published_utc.gte for cursor-based pagination.
                url = f"https://api.massive.com/v2/reference/news?order=asc&limit=1000&sort=published_utc&published_utc.gte={current_start_time}&apiKey={self.massive_api_key}"
                
                response = requests.get(url=url, timeout=30)
                
                if response.status_code == 200:
                    data = response.json()
                    results = data.get('results', [])
                    
                    if not results:
                        # Terminate loop when API returns empty results, indicating no more data available.
                        break
                    
                    last_article_time = None
                    
                    for article in results:
                        # Extract required fields for filtering and storage.
                        text = article.get('description')
                        published_utc = article.get('published_utc')
                        
                        # Skip entries without meaningful content to avoid processing null or empty descriptions.
                        if text is None or text == '':
                            continue
                        
                        # Exclude text containing non-printable or control characters that may indicate encoding corruption.
                        if not re.match(r'^[a-zA-Z0-9\s\.\,\!\?\;\:\-\_\(\)\[\]\{\}\"\'\@\#\$\%\^\&\*\+\=\<\>\|\\\/]+$', text):
                            continue 
                        
                        # Filter out entries lacking alphabetic characters, which are unlikely to be substantive news articles.
                        if not re.search(r'[a-zA-Z]', text):
                            continue

                        # Enforce English-only content to maintain consistency for downstream NLP analysis.
                        detected_lang = langdetect.detect(text)
                        if detected_lang != 'en':
                            continue
                        
                        # Use regex-based word counting for accurate tokenization across varied punctuation patterns.
                        word_count = len(re.findall(r'\b\w+\b', text))
                        if word_count <= 15:
                            # Exclude very short entries unlikely to contain substantive news content.
                            continue
                        
                        # Prevent near-duplicate articles from consecutive API pages using sliding window comparison.
                        if text in previous_texts:
                            continue
                        
                        # Maintain fixed memory footprint for duplicate detection via automatic deque eviction.
                        previous_texts.append(text)
                        
                        # Create minimal schema containing only fields required for downstream analysis to reduce storage overhead.
                        processed_record = {
                            "date":published_utc,
                            "text":text
                        }
                        
                        # Track most recent article timestamp to use as pagination cursor for next API request.
                        last_article_time = published_utc
                        
                        # Write in JSONL format to enable streaming processing without loading full dataset into memory.
                        if full_file_handle:
                            full_file_handle.write(json.dumps(article, ensure_ascii=False) + '\n')
                        
                        if processed_file_handle:
                            processed_file_handle.write(json.dumps(processed_record, ensure_ascii=False) + '\n')
                        
                        news_counter += 1
                    
                    # Terminate scraping once the configured end date boundary is reached to avoid over-fetching.
                    if last_article_time and datetime.fromisoformat(last_article_time.replace('Z', '+00:00')) >= datetime.fromisoformat(self.end_date.replace('Z', '+00:00')):
                        break
                    
                    # Advance pagination cursor by one second to prevent gaps or overlaps between requests.
                    last_dt = datetime.fromisoformat(last_article_time.replace('Z', '+00:00'))
                    next_start_dt = last_dt + timedelta(seconds=1)
                    current_start_time = next_start_dt.strftime('%Y-%m-%dT%H:%M:%SZ')
                    
                    # Enforce rate limiting to comply with API terms and avoid request throttling or blocking.
                    time.sleep(15)
                    
                else:
                    # Log HTTP error and terminate to prevent infinite retry loop on persistent failures.
                    self.logger.error(f"Error fetching news: {response.status_code}")
                    break
                    
            except Exception as e:
                # Catch unexpected exceptions to prevent silent failures and enable debugging via logs.
                self.logger.error(f"Exception fetching news: {e}")
                break
        
        # Ensure file buffers are flushed and resources are released properly.
        if full_file_handle:
            full_file_handle.close()
        
        if processed_file_handle:
            processed_file_handle.close()
        
        # Log final count for pipeline monitoring and data validation.
        self.logger.info(f"Fetched {news_counter} total articles")


    def concatenate_pre_post_files(self):
        """
        Merge pre-2024 and post-2024 news files into unified output.
        
        This method reads two JSONL-formatted input files sequentially and 
        writes their contents to a single output file using line-by-line 
        streaming to minimize RAM usage. Empty lines are skipped during 
        concatenation to maintain clean JSONL format.
        
        Returns:
            None. Output is written directly to self.raw_news_data_path.
        
        Note:
            Input files are assumed to exist and contain valid JSONL. 
            No deduplication or sorting is performed during concatenation.
        """
        # Use streaming I/O to concatenate large files without loading them entirely into memory.
        with open(self.raw_news_data_path, 'w', encoding='utf-8') as outfile:
            # Process pre-2024 data first to maintain chronological ordering in output.
            with open(self.raw_news_pre_2024_data_path, 'r', encoding='utf-8') as infile1:
                for line in infile1:
                    line = line.strip()
                    if line:  # Skip empty lines to preserve valid JSONL format.
                        outfile.write(line + '\n')

            # Append post-2024 data sequentially to maintain temporal partitioning logic.
            with open(self.raw_news_post_2024_data_path, 'r', encoding='utf-8') as infile2:
                for line in infile2:
                    line = line.strip()
                    if line:  # Skip empty lines to preserve valid JSONL format.
                        outfile.write(line + '\n')

        # Log completion message with output path for verification and downstream pipeline integration.
        print(f"Concatenation complete. Output saved to {self.raw_news_data_path}") 


    def run_scraping_pipeline(self) -> str:
        """
        Execute the end-to-end news scraping and processing workflow.
        
        This method orchestrates the complete pipeline: initializing the scraper, 
        fetching filtered news articles, concatenating temporal partitions, and 
        returning the final output path for downstream consumers.
        
        Returns:
            str: Absolute path to the concatenated news data file.
        
        Note:
            Pipeline execution is sequential; each step must complete 
            successfully before proceeding. Errors in fetch_news() will halt 
            concatenation and return incomplete results.
        """
        self.logger.info("Starting financial news scraping pipeline")
        
        # Log configured date range for audit trail and debugging reproducibility.
        self.logger.info(f"Starting financial news scraping from {self.start_date} to {self.end_date}...")
        self.fetch_news()
        # self.concatenate_pre_post_files()    

        self.logger.info(f"Financial news scraping pipeline completed. Output saved to: {self.raw_news_data_path}")

        return self.raw_news_data_path