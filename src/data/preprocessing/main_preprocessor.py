# =============================================================================
# Main Preprocessor
# =============================================================================
"""
Coordinates the end-to-end preprocessing workflow for ETF and macroeconomic data.

This module orchestrates data alignment, cleaning, transformation, feature engineering,
and sequence preparation for machine learning pipelines. It ensures temporal consistency
and prevents data leakage by applying transformations fitted on training data only.
"""

# =============================================================================
# Imports & Configuration
# =============================================================================
import gc
import argparse
import os
import json
import sys
import pandas as pd
from typing import Tuple, Dict

# Local Modules
from etf_preprocessor import ETFPreprocessor
from macro_preprocessor import MacroPreprocessor
from preprocessing_utils import save_data

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))

from utils.setup_utils import load_config, setup_logger


# =============================================================================
# MainPreprocessor Class
# =============================================================================
class MainPreprocessor:
    """
    Orchestrates the complete preprocessing pipeline for financial time series data.

    This class manages the workflow from raw data ingestion through feature engineering,
    ensuring proper temporal splits, outlier handling, normalization, and sequence creation
    for sequence-to-sequence prediction models.

    Attributes:
        config_path: Path to the YAML/JSON configuration file
        config: Loaded configuration dictionary
        etf_tickers: List of ETF ticker symbols to process
        win_lower_tail: Lower tail proportion for winsorization
        win_upper_tail: Upper tail proportion for winsorization
        train_ratio: Proportion of data for training split
        val_ratio: Proportion of data for validation split
        test_ratio: Proportion of data for testing split
        save_intermediate_steps: Flag to enable intermediate file saving
        input_window: Number of time steps for model input sequences
        output_window: Number of time steps for model output sequences
        input_dir: Directory path for intermediate input files
        output_dir: Directory path for processed output files
        logger: Configured logger instance for pipeline events
    """

    def __init__(self, config_path: str):
        """
        Initialize the MainPreprocessor with configuration parameters.

        Args:
            config_path: Path to the configuration file containing pipeline settings

        Note:
            Directory paths are resolved relative to the project root to ensure
            consistent file handling across different execution environments.
        """
        self.config_path = config_path
        self.config = load_config(config_path)
        self.etf_tickers = self.config["etf_data"]["etf_tickers"]
        self.win_lower_tail = self.config["preprocessing"]["win_lower_tail"]
        self.win_upper_tail = self.config["preprocessing"]["win_upper_tail"]
        self.train_ratio = self.config["preprocessing"]["train_ratio"]
        self.val_ratio = self.config["preprocessing"]["val_ratio"]
        self.test_ratio = self.config["preprocessing"]["test_ratio"]
        self.save_intermediate_steps = self.config["preprocessing"]["save_intermediate_steps"]
        self.input_window = self.config["preprocessing"]["input_window"]
        self.output_window = self.config["preprocessing"]["output_window"]

        main_dir_path = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
        )

        self.input_dir = os.path.join(main_dir_path, self.config["storage"]["input_dir"])
        self.output_dir = os.path.join(main_dir_path, self.config["storage"]["output_dir"])

        self.fin_holdings_dir = os.path.join(
            main_dir_path, self.config["storage"]["fin_holdings_dir"]
        )
        self.sentiment_dir = os.path.join(main_dir_path, self.config["storage"]["sentiment_dir"])

        # Setup logging
        log_path = os.path.join(
            main_dir_path, self.config["storage"]["logs_dir"], "main_preprocessor.log"
        )
        self.logger = setup_logger(__name__, log_path)

    def align_and_combine_data(self, etf_path: str, macro_path: str) -> Tuple[pd.DataFrame, Dict]:
        """
        Align ETF and macroeconomic data by date and combine them using outer join.

        Preserves all available timestamps from both datasets, filling missing values
        with NaN where data is unavailable. This approach maintains temporal coverage
        while allowing downstream imputation strategies to handle gaps appropriately.

        Args:
            etf_path: Path to the ETF data CSV file
            macro_path: Path to the macroeconomic data CSV file

        Returns:
            Tuple containing:
                - Combined DataFrame with aligned datetime index
                - Metadata dictionary with shape information and missing data statistics

        Note:
            Outer join is intentionally used instead of inner join to preserve rare
            but important macroeconomic indicators that may not align perfectly with
            ETF trading days. Missing values are handled in subsequent preprocessing steps.
        """
        self.logger.info("Starting data alignment and combination...")

        # Outer join preserves all timestamps from both sources, critical for maintaining
        # macroeconomic indicator coverage that may not align with ETF trading days.
        if etf_path and os.path.exists(etf_path):
            etf_data = pd.read_csv(etf_path, index_col=0, parse_dates=True)
            self.logger.info(f"Loaded ETF data with shape: {etf_data.shape}")
        else:
            etf_data = pd.DataFrame()
            self.logger.warning("ETF data file not found or path is empty")

        if macro_path and os.path.exists(macro_path):
            macro_data = pd.read_csv(macro_path, index_col=0, parse_dates=True)
            self.logger.info(f"Loaded macroeconomic data with shape: {macro_data.shape}")
        else:
            macro_data = pd.DataFrame()
            self.logger.warning("Macroeconomic data file not found or path is empty")

        if not etf_data.empty and not macro_data.empty:
            combined_data = pd.concat([etf_data, macro_data], axis=1, join="outer")
        else:
            self.logger.error("Missing ETF or macroeconomic or both data")
            return pd.DataFrame(), {"error": "Data missing"}

        self.logger.info(f"Combined data shape: {combined_data.shape}")

        metadata = {
            "etf_shape": etf_data.shape,
            "macro_shape": macro_data.shape,
            "combined_shape": combined_data.shape,
            "date_range": {
                "start": str(combined_data.index.min()) if not combined_data.empty else None,
                "end": str(combined_data.index.max()) if not combined_data.empty else None,
            },
            "missing_data_info": {
                "etf_missing_dates_count": (
                    len(combined_data.index.difference(etf_data.index)) if not etf_data.empty else 0
                ),
                "macro_missing_dates_count": (
                    len(combined_data.index.difference(macro_data.index))
                    if not macro_data.empty
                    else 0
                ),
            },
        }

        return combined_data, metadata

    def split_data(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into training, validation, and testing batches chronologically.

        Maintains temporal order to prevent look-ahead bias in time series modeling.
        Split points are calculated based on configured ratios applied to the total
        number of observations.

        Args:
            data: Combined DataFrame with datetime index to split

        Returns:
            Tuple of (train_data, val_data, test_data) DataFrames

        Note:
            Data is sorted by index before splitting to guarantee chronological order,
            which is critical for time series validation strategies.
        """
        self.logger.info(
            f"Splitting data into training ({self.train_ratio*100:.0f}%), validation ({self.val_ratio*100:.0f}%), and testing ({self.test_ratio*100:.0f}%) batches..."
        )

        # Prevent configuration errors that would cause incorrect data partitioning.
        total_ratio = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total_ratio - 1.0) > 1e-6:
            raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")

        # Sort data by index to ensure chronological order
        data = data.sort_index()

        # Calculate split indices based on configured ratios to maintain temporal integrity.
        n = len(data)
        train_end = int(self.train_ratio * n)
        val_end = int((self.train_ratio + self.val_ratio) * n)

        train_data = data.iloc[:train_end]
        val_data = data.iloc[train_end:val_end]
        test_data = data.iloc[val_end:]

        self.logger.info(
            f"Data split completed: Train: {len(train_data)}, Validation: {len(val_data)}, Test: {len(test_data)}"
        )

        return train_data, val_data, test_data

    def separate_etf_and_macro_data(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Separate ETF features from macroeconomic features based on column naming convention.

        Uses ticker prefix pattern matching to identify ETF-related columns, treating
        all remaining columns as macroeconomic features.

        Args:
            data: Combined DataFrame with mixed ETF and macro columns

        Returns:
            Tuple of (etf_data, macro_data) DataFrames with separated feature sets
        """
        self.logger.info("Separating ETF and macroeconomic data...")

        # Pattern matching enables flexible feature identification without hardcoding column names.
        etf_columns = [
            col for col in data.columns if any(f"{ticker}_" in col for ticker in self.etf_tickers)
        ]
        macro_columns = [col for col in data.columns if col not in etf_columns]

        etf_data = data[etf_columns] if etf_columns else pd.DataFrame()
        macro_data = data[macro_columns] if macro_columns else pd.DataFrame()

        self.logger.info(
            f"Separated data: ETF columns: {len(etf_columns)}, Macro columns: {len(macro_columns)}"
        )

        return etf_data, macro_data

    def winsorize_data(
        self,
        train_data: pd.DataFrame,
        val_data: pd.DataFrame,
        test_data: pd.DataFrame,
        lower_tail: float,
        upper_tail: float,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
        """
        Apply winsorization to limit outlier influence using training-derived thresholds.

        Computes percentile-based bounds exclusively from training data, then applies
        identical bounds to validation and test sets. This prevents data leakage by
        ensuring test set statistics do not influence transformation parameters.

        Args:
            train_data: Training DataFrame for parameter estimation
            val_data: Validation DataFrame for transformation
            test_data: Test DataFrame for transformation
            lower_tail: Proportion of lower tail to cap (e.g., 0.05 for 5th percentile)
            upper_tail: Proportion of upper tail to cap (e.g., 0.05 for 95th percentile)

        Returns:
            Tuple of (winsorized train, val, test DataFrames, metadata dictionary)

        Note:
            Each column is processed independently with its own percentile thresholds
            to accommodate different scales and distributions across features.
        """
        self.logger.info("Starting winsorization...")

        winsorized_train = train_data.copy()
        winsorized_val = val_data.copy() if val_data is not None else None
        winsorized_test = test_data.copy() if test_data is not None else None

        winsorization_params = {}

        # Process each column independently to handle heterogeneous feature distributions.
        for col in train_data.columns:
            if col in train_data.columns:
                train_col_data = train_data[col]

                if len(train_col_data) > 0:
                    lower_percentile = lower_tail * 100
                    upper_percentile = (1 - upper_tail) * 100

                    lower_limit = train_col_data.dropna().quantile(lower_percentile / 100)
                    upper_limit = train_col_data.dropna().quantile(upper_percentile / 100)

                    # Store parameters for consistent application during inference.
                    winsorization_params[col] = [float(lower_limit), float(upper_limit)]

                    # Apply winsorization using training-derived bounds to prevent data leakage.
                    train_mask = (train_col_data >= lower_limit) & (train_col_data <= upper_limit)
                    winsorized_train.loc[train_mask, col] = train_col_data[train_mask]
                    winsorized_train.loc[train_col_data < lower_limit, col] = lower_limit
                    winsorized_train.loc[train_col_data > upper_limit, col] = upper_limit

                    # Apply identical bounds to validation and test sets for consistency.
                    if winsorized_val is not None and col in val_data.columns:
                        val_col_data = val_data[col]
                        val_mask = (val_col_data >= lower_limit) & (val_col_data <= upper_limit)
                        winsorized_val.loc[val_mask, col] = val_col_data[val_mask]
                        winsorized_val.loc[val_col_data < lower_limit, col] = lower_limit
                        winsorized_val.loc[val_col_data > upper_limit, col] = upper_limit

                    if winsorized_test is not None and col in test_data.columns:
                        test_col_data = test_data[col]
                        test_mask = (test_col_data >= lower_limit) & (test_col_data <= upper_limit)
                        winsorized_test.loc[test_mask, col] = test_col_data[test_mask]
                        winsorized_test.loc[test_col_data < lower_limit, col] = lower_limit
                        winsorized_test.loc[test_col_data > upper_limit, col] = upper_limit

        metadata = {
            "winsorization_params": winsorization_params,
            "lower_tail": lower_tail,
            "upper_tail": upper_tail,
            "columns_processed": list(winsorization_params.keys()),
            "data_leakage_prevention": True,
        }

        self.logger.info(f"Winsorization completed for {len(winsorization_params)} columns.")

        return winsorized_train, winsorized_val, winsorized_test, metadata

    def create_sequence_data(
        self, train_data: pd.DataFrame, val_data: pd.DataFrame, test_data: pd.DataFrame
    ) -> Dict[str, str]:
        """
        Generate sliding window sequences for sequence-to-sequence model training.

        Creates input-output pairs where each input window predicts a future output
        window. Processes each ETF independently to maintain ticker-specific temporal
        relationships while sharing macroeconomic context across all sequences.

        Args:
            train_data: Training DataFrame with engineered features
            val_data: Validation DataFrame with engineered features
            test_data: Test DataFrame with engineered features

        Returns:
            Dictionary mapping dataset names to saved file paths for inputs and outputs

        Note:
            Sequences are written to disk in batches to manage memory usage for
            large datasets. Each output sequence includes a ticker identifier column
            for the test set to enable result attribution during evaluation.
        """
        self.logger.info("Starting sequence data creation...")

        datasets = {
            "test": test_data,
            "train": train_data,
            "val": val_data,
        }

        results = {}

        for dataset_name, dataset in datasets.items():
            # Process in batches to manage memory usage with large time series datasets.
            batch_size = 500

            input_path = os.path.join(self.input_dir, f"{dataset_name}.csv")
            output_path = os.path.join(self.output_dir, f"{dataset_name}.csv")

            for version_name in ["orig", "pr", "hyb"]:
                base_input = input_path.replace(".csv", f"_{version_name}.csv")
                base_output = output_path.replace(".csv", f"_{version_name}.csv")

                # Clear output files to ensure clean state for each pipeline execution.
                open(base_input, "w").close()
                open(base_output, "w").close()

            # Process tickers independently to maintain asset-specific temporal patterns.
            total_processed = 0
            for ticker in self.etf_tickers:
                pr_df, hyb_df = self._load_aggregate_holdings_sent(ticker)

                ticker_cols = [col for col in dataset.columns if col.startswith(f"{ticker}_")]
                if not ticker_cols:
                    continue

                ticker_data = dataset[ticker_cols].copy()
                non_ticker_cols = [
                    col
                    for col in dataset.columns
                    if not any(col.startswith(f"{e_ticker}_") for e_ticker in self.etf_tickers)
                ]
                if non_ticker_cols:
                    ticker_data = pd.concat([ticker_data, dataset[non_ticker_cols]], axis=1)

                # Ensure consistent datetime index format for reliable date-based merging.
                if not isinstance(ticker_data.index, pd.DatetimeIndex):
                    ticker_data.index = pd.to_datetime(ticker_data.index)
                # Normalize to date-only to ensure exact matching with sentiment data indices.
                ticker_data.index = ticker_data.index.normalize()

                # Apply identical normalization to sentiment data for reliable temporal alignment.
                pr_df.index = pr_df.index.normalize()
                hyb_df.index = hyb_df.index.normalize()

                # Use hash-based intersection for efficient date alignment with zero-overlap safety.
                common_dates = ticker_data.index.intersection(pr_df.index)

                if len(common_dates) == 0:
                    self.logger.warning(
                        f"Skipping {ticker}: No date overlap between ticker data "
                        f"(range: {ticker_data.index.min()} to {ticker_data.index.max()}) "
                        f"and sentiment data (range: {pr_df.index.min()} to {pr_df.index.max()})"
                    )
                    continue

                self.logger.debug(
                    f"{ticker}: {len(common_dates)}/{len(ticker_data)} dates matched with sentiment data"
                )

                # Generate three feature variants: original, PR sentiment-enhanced, HYB sentiment-enhanced.
                ticker_data_orig = ticker_data.loc[common_dates].copy()

                ticker_data_pr = ticker_data.loc[common_dates].copy()
                ticker_data_pr = ticker_data_pr.join(
                    pr_df.loc[common_dates][["weighted_sentiment"]].rename(
                        columns={"weighted_sentiment": "pr_sentiment"}
                    )
                )
                # Ensure sentiment column appears last for consistent model input structure.
                cols = [c for c in ticker_data_pr.columns if c != "pr_sentiment"] + ["pr_sentiment"]
                ticker_data_pr = ticker_data_pr[cols]

                ticker_data_hyb = ticker_data.loc[common_dates].copy()
                ticker_data_hyb = ticker_data_hyb.join(
                    hyb_df.loc[common_dates][["weighted_sentiment"]].rename(
                        columns={"weighted_sentiment": "hyb_sentiment"}
                    )
                )
                cols = [c for c in ticker_data_hyb.columns if c != "hyb_sentiment"] + [
                    "hyb_sentiment"
                ]
                ticker_data_hyb = ticker_data_hyb[cols]

                # Reset index after alignment to enable integer-based sequence windowing.
                ticker_data_orig = ticker_data_orig.reset_index(drop=True)
                ticker_data_pr = ticker_data_pr.reset_index(drop=True)
                ticker_data_hyb = ticker_data_hyb.reset_index(drop=True)

                # Process each sentiment variant through the sequence generation pipeline.
                for version_name, version_data in [
                    ("orig", ticker_data_orig),
                    ("pr", ticker_data_pr),
                    ("hyb", ticker_data_hyb),
                ]:
                    base_input = input_path.replace(".csv", f"_{version_name}.csv")
                    base_output = output_path.replace(".csv", f"_{version_name}.csv")

                    version_data = self._reorganize_columns(version_data)
                    etf_nan_mask = version_data["Open"].isna()
                    version_data = version_data[~etf_nan_mask]

                    sequence_start_idx = 0
                    dataset_len = len(version_data)

                    while (
                        sequence_start_idx
                        < dataset_len - self.input_window - self.output_window + 1
                    ):
                        sequences_possible = (
                            dataset_len
                            - sequence_start_idx
                            - self.input_window
                            - self.output_window
                            + 1
                        )
                        sequences_in_batch = min(batch_size, sequences_possible)
                        if sequences_in_batch <= 0:
                            break

                        input_sequences, output_sequences = [], []
                        for i in range(sequences_in_batch):
                            idx = sequence_start_idx + i
                            input_seq = version_data.iloc[idx : idx + self.input_window]
                            output_seq = version_data.iloc[
                                idx
                                + self.input_window : idx
                                + self.input_window
                                + self.output_window
                            ][["Close"]]
                            input_sequences.append(input_seq.values.flatten())
                            output_sequences.append(output_sequences.append(output_seq.values.flatten()))

                        if input_sequences:
                            pd.DataFrame(input_sequences).to_csv(
                                base_input, mode="a", header=False, index=False
                            )
                            output_batch_df = pd.DataFrame(output_sequences)
                            if True:
                                output_batch_df["7"] = ticker
                            output_batch_df.to_csv(base_output, mode="a", header=False, index=False)
                            total_processed += len(input_sequences)

                            # Release memory after batch processing to prevent accumulation.
                            del input_sequences, output_sequences, output_batch_df
                            gc.collect()

                        sequence_start_idx += sequences_in_batch

            results[f"{dataset_name}_input_path"] = input_path
            results[f"{dataset_name}_output_path"] = output_path

            self.logger.info(
                f"Saved {dataset_name} sequence data: inputs to {input_path}, outputs to {output_path}. Total sequences: {total_processed}"
            )

        self.logger.info("Sequence data creation completed.")
        return results

    def _load_aggregate_holdings_sent(self, ticker: str):
        """
        Load and aggregate holdings and sentiment data for a specific ETF ticker.

        Reads holdings weights from JSONL file and computes weighted sentiment scores
        by combining holdings proportions with sentiment scores from PR and HYB_5 sources.
        Normalizes holdings weights to sum to 1.0 and aligns sentiment data chronologically.

        Args:
            ticker: ETF ticker symbol to load data for

        Returns:
            Tuple of (pr_df, hyb_df) DataFrames containing weighted sentiment scores
            indexed by date, sorted chronologically

        Note:
            Handles malformed JSON entries gracefully by logging warnings and continuing
            processing. Sentiment scores are weighted by normalized holdings proportions,
            with missing holdings treated as zero weight. HYB variant uses 'hyb_5' source file.
        """
        holdings_path = os.path.join(self.fin_holdings_dir, f"{ticker}.jsonl")
        holdings = {}
        sentiment = {}

        with open(holdings_path, "r", encoding="utf-8") as f:
            try:
                holdings = json.loads(f.readline())
            except json.JSONDecodeError as e:
                self.logger.warning(f"Warning: Failed to parse JSON at {holdings_path} - {e}")

        for name in ["pr", "hyb_5"]:
            senti_path = os.path.join(self.sentiment_dir, f"sentiment_{name}.jsonl")
            with open(senti_path, "r", encoding="utf-8") as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                        date = record.get("date")
                        senti = record.get("senti_score")

                        sentiment[date] = senti

                    except json.JSONDecodeError as e:
                        # Log warning but continue processing to maintain pipeline resilience.
                        self.logger.warning(
                            f"Warning: Skipping malformed JSON at {senti_path}:{line_num} - {e}"
                        )
                    import pandas as pd

            # Normalize holdings weights to ensure proportional contribution to sentiment scores.
            total_weight = sum(holdings.values())
            norm_holdings = (
                {k: v / total_weight for k, v in holdings.items()} if total_weight else holdings
            )

            # Compute weighted sentiment efficiently by iterating over sentiment entries only.
            weighted_scores = {
                date: sum(norm_holdings.get(qid, 0.0) * score for qid, score in id_scores.items())
                for date, id_scores in sentiment.items()
            }

            # Build chronologically sorted DataFrame for reliable temporal alignment.
            df = pd.DataFrame({"weighted_sentiment": weighted_scores})
            df.index = pd.to_datetime(df.index)
            df.sort_index(inplace=True)

            if name == "pr":
                pr_df = df
            elif name == "hyb_5":
                hyb_df = df

        return pr_df, hyb_df

    def _reorganize_columns(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Reorder columns to group cyclic features, ETF features, and macro features.

        Establishes a consistent feature ordering that facilitates model input construction
        and interpretation. Also standardizes column names by removing ticker prefixes
        from ETF-dependent features since each sequence processes one ticker at a time.

        Args:
            data: DataFrame with original column arrangement

        Returns:
            DataFrame with columns reordered as [cyclic, etf, macro] and cleaned headers

        Note:
            Column order is: (1) cyclic time features for temporal patterns,
            (2) ETF OHLCV and technical indicators for asset-specific signals,
            (3) macroeconomic indicators for broader market context.
        """
        cyclic_cols = []
        etf_cols = []
        macro_cols = []

        # Preserve original column order within each feature category for interpretability.
        for col in data.columns:
            col_lower = col.lower()
            has_day_month = "day" in col_lower or "month" in col_lower
            has_sin_cos = "sin" in col_lower or "cos" in col_lower
            if has_day_month and has_sin_cos:
                cyclic_cols.append(col)

        for col in data.columns:
            if (
                not any(col.startswith(f"{ticker}_") for ticker in self.etf_tickers)
                and col not in cyclic_cols
            ):
                macro_cols.append(col)

        for col in data.columns:
            if (
                any(col.startswith(f"{ticker}_") for ticker in self.etf_tickers)
                and col not in cyclic_cols
            ):
                etf_cols.append(col)

        new_column_order = cyclic_cols + etf_cols + macro_cols

        reordered_data = data[new_column_order]

        # Remove ticker prefixes to enable ticker-agnostic model training on individual sequences.
        new_headers = []
        for col in reordered_data.columns:
            is_etf_dependent = any(col.startswith(f"{ticker}_") for ticker in self.etf_tickers)

            if is_etf_dependent:
                for ticker in self.etf_tickers:
                    if col.startswith(f"{ticker}_"):
                        new_header = col[len(f"{ticker}_") :]
                        new_headers.append(new_header)
                        break
            else:
                new_headers.append(col)

        reordered_data.columns = new_headers

        return reordered_data

    # =============================================================================
    # Pipeline Execution
    # =============================================================================
    def run_preprocessing_pipeline(self, etf_path: str, macro_path: str) -> Dict[str, str]:
        """
        Execute the complete preprocessing workflow from raw data to model-ready sequences.

        The pipeline follows a strict order to ensure data integrity:
        1. Align and merge ETF/macro data sources
        2. Handle missing values with appropriate imputation strategies
        3. Split data chronologically to prevent temporal leakage
        4. Separate feature types for targeted preprocessing
        5. Transform ETF data (log returns, winsorization, normalization)
        6. Transform macro data (winsorization, normalization)
        7. Engineer technical indicators and cyclic time features
        8. Apply LASSO feature selection on macro features
        9. Combine processed features and persist results
        10. Save transformation parameters for inference reproducibility

        Args:
            etf_path: File path to raw ETF data CSV
            macro_path: File path to raw macroeconomic data CSV

        Returns:
            Dictionary containing:
                - File paths to saved train/val/test datasets
                - Alignment metadata for auditability
                - Final processed DataFrames for immediate use

        Note:
            Intermediate steps are conditionally saved based on configuration to
            balance debugging capability with storage efficiency. All transformations
            are fitted on training data only to maintain evaluation validity.
        """
        self.logger.info("Starting main preprocessing pipeline")

        combined_data, align_metadata = self.align_and_combine_data(etf_path, macro_path)

        if combined_data.empty:
            self.logger.error("Main preprocessing pipeline failed - no combined data")
            return {"error": "No combined data available"}

        if self.save_intermediate_steps:
            save_data(combined_data, "aligned", "raw", "combined", self.config)

        etf_preprocessor = ETFPreprocessor(self.config_path)
        macro_preprocessor = MacroPreprocessor(self.config_path)

        # Forward-fill then backward-fill preserves temporal structure while minimizing gaps.
        macro_data, _ = macro_preprocessor.preprocess_missing_data(combined_data)

        if self.save_intermediate_steps:
            save_data(macro_data, "macro_missing_handled", "raw", "combined", self.config)

        # Remove rows with no ETF data to avoid training on empty feature sets.
        etf_data, _ = etf_preprocessor.remove_all_empty_etf_rows(macro_data)

        if self.save_intermediate_steps:
            save_data(etf_data, "rows_filtered", "raw", "combined", self.config)

        # Linear interpolation maintains continuity in ETF time series for technical indicator calculation.
        processed_data, _ = etf_preprocessor.preprocess_missing_data(etf_data)

        if self.save_intermediate_steps:
            save_data(processed_data, "etf_missing_handled", "raw", "combined", self.config)

        train_data, val_data, test_data = self.split_data(processed_data)

        if self.save_intermediate_steps:
            save_data(train_data, "split", "train", "combined", self.config)
            save_data(val_data, "split", "val", "combined", self.config)
            save_data(test_data, "split", "test", "combined", self.config)

        train_etf, train_macro = self.separate_etf_and_macro_data(train_data)
        val_etf, val_macro = self.separate_etf_and_macro_data(val_data)
        test_etf, test_macro = self.separate_etf_and_macro_data(test_data)

        if self.save_intermediate_steps:
            save_data(train_etf, "separated", "train", "etf", self.config)
            save_data(train_macro, "separated", "train", "macro", self.config)
            save_data(val_etf, "separated", "val", "etf", self.config)
            save_data(val_macro, "separated", "val", "macro", self.config)
            save_data(test_etf, "separated", "test", "etf", self.config)
            save_data(test_macro, "separated", "test", "macro", self.config)

        train_etf_log, _ = etf_preprocessor.calculate_log_returns(train_etf)
        val_etf_log, _ = etf_preprocessor.calculate_log_returns(val_etf)
        test_etf_log, _ = etf_preprocessor.calculate_log_returns(test_etf)

        if self.save_intermediate_steps:
            save_data(train_etf_log, "log_returns", "train", "etf", self.config)
            save_data(val_etf_log, "log_returns", "val", "etf", self.config)
            save_data(test_etf_log, "log_returns", "test", "etf", self.config)

        train_etf_winsorized, val_etf_winsorized, test_etf_winsorized, winsor_metadata = (
            self.winsorize_data(
                train_etf_log, val_etf_log, test_etf_log, self.win_lower_tail, self.win_upper_tail
            )
        )

        if self.save_intermediate_steps:
            save_data(train_etf_winsorized, "winsorized", "train", "etf", self.config)
            save_data(val_etf_winsorized, "winsorized", "val", "etf", self.config)
            save_data(test_etf_winsorized, "winsorized", "test", "etf", self.config)

        train_etf_norm, val_etf_norm, test_etf_norm, _ = etf_preprocessor.normalize_data(
            train_etf_winsorized, val_etf_winsorized, test_etf_winsorized
        )

        if self.save_intermediate_steps:
            save_data(train_etf_norm, "normalized", "train", "etf", self.config)
            save_data(val_etf_norm, "normalized", "val", "etf", self.config)
            save_data(test_etf_norm, "normalized", "test", "etf", self.config)

        train_macro_winsorized, val_macro_winsorized, test_macro_winsorized, winsor_metadata = (
            self.winsorize_data(
                train_macro, val_macro, test_macro, self.win_lower_tail, self.win_upper_tail
            )
        )

        if self.save_intermediate_steps:
            save_data(train_macro_winsorized, "winsorized", "train", "macro", self.config)
            save_data(val_macro_winsorized, "winsorized", "val", "macro", self.config)
            save_data(test_macro_winsorized, "winsorized", "test", "macro", self.config)

        train_macro_norm, val_macro_norm, test_macro_norm, _ = macro_preprocessor.normalize_data(
            train_macro_winsorized, val_macro_winsorized, test_macro_winsorized
        )

        if self.save_intermediate_steps:
            save_data(train_macro_norm, "normalized", "train", "macro", self.config)
            save_data(val_macro_norm, "normalized", "val", "macro", self.config)
            save_data(test_macro_norm, "normalized", "test", "macro", self.config)

        train_etf_features, _ = etf_preprocessor.create_technical_indicators(train_etf_norm, True)
        val_etf_features, _ = etf_preprocessor.create_technical_indicators(val_etf_norm, False)
        test_etf_features, _ = etf_preprocessor.create_technical_indicators(test_etf_norm, False)

        train_etf_features, _ = etf_preprocessor.create_cyclic_features(train_etf_features)
        val_etf_features, _ = etf_preprocessor.create_cyclic_features(val_etf_features)
        test_etf_features, _ = etf_preprocessor.create_cyclic_features(test_etf_features)

        train_etf_features, _ = etf_preprocessor.remove_incomplete_rows(train_etf_features)
        val_etf_features, _ = etf_preprocessor.remove_incomplete_rows(val_etf_features)
        test_etf_features, _ = etf_preprocessor.remove_incomplete_rows(test_etf_features)

        if self.save_intermediate_steps:
            save_data(train_etf_features, "feature_engineered", "train", "etf", self.config)
            save_data(val_etf_features, "feature_engineered", "val", "etf", self.config)
            save_data(test_etf_features, "feature_engineered", "test", "etf", self.config)

        close_cols = [col for col in train_etf_features.columns if col.endswith("_Close")]

        train_macro_with_etf = pd.concat([train_macro_norm, train_etf_features[close_cols]], axis=1)
        val_macro_with_etf = pd.concat([val_macro_norm, val_etf_features[close_cols]], axis=1)
        test_macro_with_etf = pd.concat([test_macro_norm, test_etf_features[close_cols]], axis=1)

        if self.save_intermediate_steps:
            save_data(train_macro_with_etf, "with_etf_returns", "train", "macro", self.config)
            save_data(val_macro_with_etf, "with_etf_returns", "val", "macro", self.config)
            save_data(test_macro_with_etf, "with_etf_returns", "test", "macro", self.config)

        train_macro_selected, val_macro_selected, test_macro_selected, _ = (
            macro_preprocessor.feature_selection_lasso(
                train_macro_with_etf, val_macro_with_etf, test_macro_with_etf
            )
        )

        if self.save_intermediate_steps:
            save_data(train_macro_selected, "feature_selected", "train", "macro", self.config)
            save_data(val_macro_selected, "feature_selected", "val", "macro", self.config)
            save_data(test_macro_selected, "feature_selected", "test", "macro", self.config)

        train_final = pd.concat([train_etf_features, train_macro_selected], axis=1)
        val_final = pd.concat([val_etf_features, val_macro_selected], axis=1)
        test_final = pd.concat([test_etf_features, test_macro_selected], axis=1)

        train_path = save_data(train_final, "final", "train", "combined", self.config)
        val_path = save_data(val_final, "final", "val", "combined", self.config)
        test_path = save_data(test_final, "final", "test", "combined", self.config)

        self.logger.info(f"Main preprocessing pipeline completed.")
        self.logger.info(f"Train data saved to: {train_path}")
        self.logger.info(f"Validation data saved to: {val_path}")
        self.logger.info(f"Test data saved to: {test_path}")

        results = {
            "train_data_path": train_path,
            "val_data_path": val_path,
            "test_data_path": test_path,
            "align_metadata": align_metadata,
        }

        return results, train_final, val_final, test_final


# =============================================================================
# Entry Point
# =============================================================================
def main():
    """
    Command-line entry point for executing the preprocessing pipeline.

    Parses configuration path argument, resolves file paths relative to project
    root, and orchestrates the full pipeline execution with error handling.

    Note:
        Configuration file path is required and resolved from the current working
        directory to support flexible deployment environments.
    """
    parser = argparse.ArgumentParser(description="Run the main preprocessing pipeline")
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        required=True,
        help="Path to the configuration file (no default - must be provided)",
    )

    args = parser.parse_args()

    # Enforce configuration requirement to prevent silent failures from missing settings.
    if not args.config:
        parser.error("Config path is required. Please provide --config/-c argument.")

    # Resolve config path relative to working directory for deployment flexibility.
    abs_config_path = os.path.join(os.path.abspath("."), args.config)

    config = load_config(abs_config_path)

    main_dir_path = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
    )

    etf_path = os.path.join(main_dir_path, config["storage"]["raw"]["etf_data_path"])
    macro_path = os.path.join(main_dir_path, config["storage"]["raw"]["macro_data_path"])

    preprocessor = MainPreprocessor(abs_config_path)
    results, train_final, val_final, test_final = preprocessor.run_preprocessing_pipeline(
        etf_path, macro_path
    )
    print("Preprocessing completed successfully!")

    if "error" in results:
        print(f"Error during preprocessing: {results['error']}")
        exit(1)

    gc.collect()

    # Generate sliding window sequences for sequence-to-sequence model training.
    sequence_results = preprocessor.create_sequence_data(train_final, val_final, test_final)

    print("Sequence data creation completed successfully!")


if __name__ == "__main__":
    main()