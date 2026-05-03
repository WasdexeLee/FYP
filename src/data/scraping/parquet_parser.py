# =============================================================================
# MODULE: Parquet Parser
# =============================================================================
"""
This module provides functionality to parse Apache Parquet files and convert
them to JSONL (JSON Lines) format for downstream processing. It includes
configurable column selection, text filtering, and batched processing for
memory efficiency.
"""

import pyarrow.parquet as pq
import re

# =============================================================================
# Local Module Imports
# =============================================================================
# Extend Python path to support imports from project root directory.
# This enables consistent module resolution across different execution contexts.
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))

from utils.setup_utils import load_config, setup_logger


class ParquetParser:
    """
    Parser for converting Parquet files to JSONL format with configurable filtering.
    
    This class handles loading configuration, resolving file paths relative to the
    project root, and performing batched conversion with optional column selection
    and text-length filtering.
    
    Attributes:
        config: Loaded configuration dictionary from the provided config path.
        source_file: Absolute path to the input Parquet file.
        save_file: Absolute path for the output JSONL file.
        logger: Configured logger instance for this module.
    """
    
    def __init__(self, config_path: str, source_file: str, save_file: str):
        """
        Initialize the ParquetParser with configuration and file paths.
        
        Args:
            config_path: Path to the configuration file (relative to project root).
            source_file: Path to the Parquet file to be parsed (relative to project root).
            save_file: Path where the converted JSONL file should be saved (relative to project root).
        
        Note:
            All file paths are resolved relative to the project root directory,
            determined by traversing up four levels from this file's location.
        """
        self.config = load_config(config_path)
        
        # Navigate up four directory levels to establish project root for consistent path resolution.
        main_dir_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))

        self.source_file = os.path.join(main_dir_path, source_file)
        self.save_file = os.path.join(main_dir_path, save_file)

        # Configure logger to write to project logs directory with module-specific filename.
        logs_dir = os.path.join(main_dir_path, self.config['storage']['logs_dir'], 'parquet_parser.log')
        self.logger = setup_logger(__name__, logs_dir)


    def parse_parquet_to_jsonl(self):
        """
        Convert the configured Parquet file to JSONL format with filtering.
        
        Processes the input Parquet file in batches to manage memory usage,
        selects only specified columns, and filters rows where the 'text'
        field contains more than 15 words. Results are written incrementally
        to the output JSONL file.
        
        Returns:
            None. Results are written directly to the configured output file.
        
        Note:
            - Only rows with 'text' values containing >15 words are retained.
            - Processing uses batch_size=10000 for memory efficiency.
            - Progress is printed to console; final count is logged.
        """
        # Retain only date and text fields to reduce memory footprint and output size.
        columns_to_keep = ['date', 'text']
        
        self.logger.info(f"Parsing parquet file from {self.source_file} to {self.save_file}")
        
        parquet_file = pq.ParquetFile(self.source_file)
        
        with open(self.save_file, 'w', encoding='utf-8') as f_out:
            row_count = 0
            
            # Stream data in batches to maintain low memory usage during large file processing.
            for batch in parquet_file.iter_batches(batch_size=10000):
                # Project only required columns at the Arrow layer for early data reduction.
                batch = batch.select([col for col in columns_to_keep if col in batch.schema.names])
                
                # Convert to pandas to leverage convenient string methods for text filtering.
                df = batch.to_pandas()
                
                # Apply word-count heuristic to filter out short or low-content text entries.
                text_mask = df['text'].apply(lambda x: isinstance(x, str) and len(re.findall(r'\b\w+\b', x)) > 15)
                
                filtered_df = df[text_mask]
                
                if not filtered_df.empty:
                    # Write results incrementally to avoid accumulating large datasets in memory.
                    json_lines = filtered_df.to_json(orient='records', lines=True)
                    f_out.write(json_lines + '\n')
                    
                    row_count += len(filtered_df)
                    # Update console progress using carriage return to avoid line clutter.
                    print(f"+ Processed {row_count} rows", end='\r')
        
        # Record final row count for pipeline monitoring and audit trails.
        self.logger.info(f"Successfully parsed {row_count} rows from parquet to JSON")


    def run_parsing_pipeline(self) -> str:
        """
        Execute the complete Parquet-to-JSONL conversion pipeline.
        
        Orchestrates the parsing workflow by invoking the conversion method
        and logging pipeline start/completion events. Provides a single entry
        point for external callers.
        
        Returns:
            str: Absolute path to the saved JSONL output file.
        
        Note:
            This method assumes configuration and file paths were validated
            during initialization. Errors during parsing are logged but not
            raised; callers should verify output file existence post-execution.
        """
        self.logger.info("Starting parquet parsing pipeline")
        
        # Delegate to core conversion method with pre-configured parameters.
        self.logger.info(f"Starting parquet parsing for file: {self.source_file}")
        self.parse_parquet_to_jsonl()
        
        # Emit completion event with output path to support downstream workflow orchestration.
        self.logger.info(f"Parquet parsing pipeline completed. Output saved to: {self.save_file}")

        return self.save_file