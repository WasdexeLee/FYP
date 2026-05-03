"""
LLM-Based Sentiment Scoring & Aggregation Pipeline for KG-Enhanced ETF Prediction

This module orchestrates sentiment extraction from financial news using local open-source
LLMs, then aggregates entity-level scores for knowledge graph integration. Designed for
batch processing with date-boundary awareness to ensure temporal consistency in downstream
ETF prediction models.

Note: PyTorch backend required for Llama 3.1/Gemma support. Output is framework-agnostic
JSONL compatible with TensorFlow/KG pipelines. Minimal dependencies: torch, transformers,
bitsandbytes (optional 4-bit quantization).

Output schema:
{"date": "2024-01-15", "entity_sentiments": {"AAPL": {"score": 0.75, "weight": 0.9, "doc_count": 3}}}
"""

# =============================================================================
# Imports & Configuration
# =============================================================================

import json
import argparse
import sys
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict
from tqdm import tqdm

import numpy as np

# Local Modules
# Extend Python path to enable imports from project root, supporting modular architecture.
_project_root: Path = Path(__file__).resolve().parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.append(str(_project_root))

from data.sentiment.models import EntitySentiment, AggregatedEntitySentiment
from data.sentiment.senti_llm import SentimentLLM
from utils.setup_utils import load_config, setup_logger


# =============================================================================
# Main Pipeline
# =============================================================================
class SentimentPipeline:
    """
    End-to-end sentiment processing pipeline with PyTorch-native LLM inference.

    Manages batched news processing, date-boundary aware aggregation, and JSONL output
    generation for knowledge graph integration. Implements weighted averaging to combine
    multiple sentiment signals per entity per date.

    Attributes:
        config: Loaded YAML configuration dictionary.
        logger: Configured logger instance for pipeline events.
        llm: Initialized SentimentLLM instance for batch inference.
        min_weight_threshold: Minimum contextual weight for including sentiment in aggregation.
    """

    def __init__(self, config_path: Path):
        """
        Initialize pipeline with configuration and dependencies.

        Args:
            config_path: Path to YAML configuration file defining paths and parameters.
        """
        self.config = load_config(config_path)

        self.to_parse_batch: int = self.config["pipeline"]["to_parse_batch"]
        self.curr_batch: int = self.config["pipeline"]["curr_batch"]
        self.min_weight_threshold: float = self.config["pipeline"]["min_weight_threshold"]

        current_file = Path(__file__).resolve()
        main_dir_path = current_file.parent.parent.parent.parent

        logs_dir = main_dir_path / self.config["storage"]["logs_dir"] / "senti_pipeline.log"
        # Initialize logger with file handler for persistent pipeline event tracking.
        self.logger = setup_logger(__name__, logs_dir)

        self.fin_news_path: Path = main_dir_path / self.config["storage"]["fin_news_path"]
        self.senti_path: Path = main_dir_path / self.config["storage"]["senti_path"]

        self.llm = SentimentLLM(config_path=config_path)

    def run(self, input_path: Optional[Path] = None) -> None:
        """
        Execute the full sentiment extraction and aggregation pipeline.

        Processes news records in batches, respecting date boundaries to ensure temporal
        consistency. Uses batched LLM inference for efficiency, then aggregates scores
        via weighted averaging before writing to JSONL output.

        Args:
            input_path: Optional override for input news file path.

        Note: Pipeline maintains state across batches via curr_batch counter for resumability.
        """
        if input_path:
            self.fin_news_path = input_path

        self.logger.info(f"Starting pipeline: {self.fin_news_path} → {self.senti_path}")

        parsed_rows: int = 0
        news_records: List[Dict[str, str]] = []

        with open(self.fin_news_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    if "text" in record and "date" in record:
                        news_records.append(record)
                        parsed_rows += 1

                        if parsed_rows >= self.to_parse_batch:
                            # Partition records to process complete date groups while preserving 
                            # the last date's records for continuity with the next batch.
                            grouped_records, pending_records, last_processed_date = (
                                self._partition_by_date_boundary(news_records)
                            )

                            if grouped_records:
                                sentiments = {}

                                for date, records in tqdm(
                                    grouped_records.items(), desc="Processing dates"
                                ):
                                    # Extract text documents for batch inference to maximize 
                                    # GPU utilization and minimize per-request overhead.
                                    docs: List[str] = [record.get("text", "") for record in records]

                                    batch_results: List[EntitySentiment] = (
                                        self.llm.generate_sentiment_batch(docs)
                                    )

                                    if batch_results:
                                        sentiments[date] = batch_results

                                aggregated = self._aggregate_by_date(sentiments)
                                self._write_sentiment_jsonl(aggregated)

                            parsed_rows = 0
                            news_records = pending_records

                            self.curr_batch += 1
                            self.logger.info(
                                f"Processed till date of : {last_processed_date}. Batch {self.curr_batch}"
                            )
                    else:
                        # Log warning for malformed records to aid data quality monitoring.
                        self.logger.warning(f"Line {line_num}: Missing 'text' or 'date' field")
                except json.JSONDecodeError as e:
                    # Log parsing errors with line context for debugging data ingestion issues.
                    self.logger.error(f"Line {line_num}: Invalid JSON - {e}")

        # Process any remaining records that did not fill a complete batch threshold.
        if news_records:
            grouped_records, pending_records, last_processed_date = (
                self._partition_by_date_boundary(news_records)
            )

            for record in pending_records:
                date_key = self._parse_date_key(record.get("date"))
                if date_key is None:
                    continue

                if date_key not in grouped_records:
                    last_processed_date = date_key
                    grouped_records[date_key] = []

                grouped_records[date_key].append(record)

            if grouped_records:
                sentiments = {}

                for date, records in tqdm(grouped_records.items(), desc="Processing dates"):
                    docs: List[str] = [record.get("text", "") for record in records]

                    batch_results: List[EntitySentiment] = self.llm.generate_sentiment_batch(docs)

                    if batch_results:
                        sentiments[date] = batch_results

                aggregated = self._aggregate_by_date(sentiments)
                self._write_sentiment_jsonl(aggregated)

            self.curr_batch += 1
            self.logger.info(
                f"Processed till date of : {last_processed_date}. Batch {self.curr_batch}"
            )

    def _aggregate_by_date(
        self, all_sentiments: Dict[str, List[EntitySentiment]]
    ) -> Dict[str, Dict[str, AggregatedEntitySentiment]]:
        """
        Aggregate entity sentiments per date using weighted averaging.

        Combines multiple sentiment signals for the same entity on the same date,
        weighting each by its contextual relevance. Filters out low-confidence signals
        below the configured threshold.

        Formula: FinalScore = Σ(scoreᵢ × weightᵢ) / Σ(weightᵢ)

        Args:
            all_sentiments: Dictionary mapping date strings to lists of EntitySentiment objects.

        Returns:
            Dictionary mapping dates to entity-name-to-AggregatedEntitySentiment mappings.

        Note: Entities with total_weight <= 0 default to score 0.0 to avoid division errors.
        """
        aggregated = {}

        for date, sentiments in all_sentiments.items():
            entity_groups = defaultdict(list)
            for sent in sentiments:
                # Filter out low-confidence signals to improve aggregation quality.
                if sent.contextual_weight >= self.min_weight_threshold:
                    entity_groups[sent.entity_name].append(sent)

            date_results = {}
            for entity_name, entries in entity_groups.items():
                scores = np.array([e.sentiment_score for e in entries])
                weights = np.array([e.contextual_weight for e in entries])

                total_weight = np.sum(weights)
                if total_weight > 0:
                    final_score = np.sum(scores * weights) / total_weight
                else:
                    final_score = 0.0

                date_results[entity_name] = AggregatedEntitySentiment(
                    entity_name=entity_name,
                    final_score=float(final_score),
                    total_weight=float(total_weight),
                )

            if date_results:
                aggregated[date] = date_results

        return aggregated

    def _write_sentiment_jsonl(
        self,
        aggregated: Dict[str, Dict[str, AggregatedEntitySentiment]],
    ) -> None:
        """
        Write aggregated sentiment results to JSONL output file.

        Appends date-sorted records to the output file, creating parent directories
        if needed. Each line is a valid JSON object for stream processing compatibility.

        Args:
            aggregated: Dictionary of date-keyed aggregated sentiment results.

        Note: Uses append mode ('a') to support incremental batch processing.
        """
        # Ensure output directory exists before writing to prevent file I/O errors.
        self.senti_path.parent.mkdir(parents=True, exist_ok=True)

        with open(self.senti_path, "a", encoding="utf-8") as f:
            for date in sorted(aggregated.keys()):
                record = {
                    "date": date,
                    "entity_sentiments": {
                        name: data.to_dict() for name, data in aggregated[date].items()
                    },
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        self.logger.info(f"Saved {len(aggregated)} date entries to {self.senti_path}")

    def _partition_by_date_boundary(
        self, news_records: List[Dict[str, str]]
    ) -> Tuple[Dict[str, List[Dict[str, str]]], List[Dict[str, Any]], str]:
        """
        Partition news records into completed date groups and pending records.

        Ensures temporal consistency by processing all but the last date group,
        carrying forward incomplete date data to the next batch. Critical for
        maintaining accurate time-series aggregation across batch boundaries.

        Args:
            news_records: List of news record dictionaries with date metadata.

        Returns:
            Tuple containing:
                - completed_groups: Dict of fully-contained date groups ready for processing.
                - pending_records: List of records from the last date to carry forward.
                - last_processed_date: Date string of the most recently completed group.

        Note: Returns empty completed_groups if fewer than two distinct dates present.
        """
        if not news_records:
            return {}, [], "None"

        grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
        date_order: List[str] = []

        for record in news_records:
            date_key = self._parse_date_key(record.get("date"))
            if date_key is None:
                continue

            if date_key not in grouped:
                date_order.append(date_key)

            grouped[date_key].append(record)

        if len(date_order) < 2:
            # Insufficient date diversity to process; return all records as pending.
            return defaultdict(list), news_records, "None"

        completed = {date: grouped[date] for date in date_order[:-1]}
        pending = grouped[date_order[-1]]

        return completed, pending, date_order[-2]

    def _parse_date_key(self, date_str: str) -> str:
        """
        Extract YYYY-MM-DD date key from ISO 8601 datetime string.

        Normalizes timezone indicators ('Z' suffix) for compatibility with Python <3.11.
        Provides fallback parsing for edge cases to ensure robust date grouping.

        Args:
            date_str: ISO 8601 formatted datetime string (e.g., "2024-01-15T10:30:00Z").

        Returns:
            Date key in YYYY-MM-DD format, or 'unknown' if parsing fails.

        Note: Fallback to string slicing assumes well-formed ISO dates; log warnings
        if unexpected formats appear in production data.
        """
        if not date_str:
            return "unknown"
        # Normalize 'Z' to '+00:00' for fromisoformat() compatibility with Python versions prior to 3.11.
        normalized = date_str.replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(normalized)
            return dt.date().isoformat()  # Returns "YYYY-MM-DD"
        except (ValueError, AttributeError):
            # Fallback parsing for edge cases; assumes well-formed ISO date strings.
            return date_str[:10] if len(date_str) >= 10 else "unknown"


def main():
    """
    Entry point for command-line execution.

    Parses arguments, initializes pipeline, and executes run method. Supports
    dry-run mode for testing with minimal data.

    Args:
        --config: Path to YAML configuration file (required).
        --dry-run: Process first 3 records only for testing purposes.
    """
    parser = argparse.ArgumentParser(
        description="LLM-based sentiment scoring (PyTorch native) for KG-enhanced ETF prediction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
  python sentiment_scorer.py -c config/sentiment_config.yaml \\
        """,
    )

    parser.add_argument("-c", "--config", type=Path, required=True, help="Path to YAML config")
    parser.add_argument("--dry-run", action="store_true", help="Process first 3 records only")

    args = parser.parse_args()

    pipeline = SentimentPipeline(args.config)
    pipeline.run()


if __name__ == "__main__":
    main()