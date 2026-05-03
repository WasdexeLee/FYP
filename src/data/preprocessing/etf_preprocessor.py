# =============================================================================
# ETF Data Preprocessor Module
# =============================================================================

"""
Preprocess ETF data for machine learning pipelines with leakage prevention.

This module handles preprocessing of ETF data including missing data handling,
log returns calculation, normalization, and feature engineering.

The preprocessor is designed to maintain data integrity across train/validation/test
splits by fitting scalers only on training data to prevent look-ahead bias.
"""

# =============================================================================
# Imports & Configuration
# =============================================================================

import pandas as pd
import numpy as np
import joblib
from typing import Tuple, Dict
from sklearn.preprocessing import MinMaxScaler

# Local Modules
# Extend Python path to enable imports from project root for modular architecture
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))

from utils.setup_utils import load_config, setup_logger


# =============================================================================
# ETFPreprocessor Class
# =============================================================================

class ETFPreprocessor:
    """
    Preprocess ETF data with consistent transformations across dataset splits.
    
    This class ensures consistent preprocessing across training, validation,
    and test datasets while preventing data leakage through proper scaler
    fitting strategies.
    
    Attributes:
        config: Configuration dictionary loaded from YAML file
        etf_tickers: List of ETF ticker symbols to process
        rsi_period: Lookback period for RSI calculation
        sma_short_period: Short-term moving average window
        sma_long_period: Long-term moving average window
        logger: Configured logger instance for this module
        scalers: Dictionary storing fitted MinMaxScaler instances per feature type
    """
    
    def __init__(self, config_path: str):
        """
        Initialize the ETFPreprocessor with configuration.
        
        Args:
            config_path: Path to the configuration YAML file containing preprocessing
                parameters and storage paths.
        
        Note:
            Scalers are initialized as empty dictionaries and populated during
            the normalize_data() and create_technical_indicators() methods.
        """
        self.config = load_config(config_path)
        self.etf_tickers = self.config['etf_data']['etf_tickers']
        self.rsi_period = self.config['preprocessing']['rsi_period']
        self.sma_short_period = self.config['preprocessing']['sma_short_period']
        self.sma_long_period = self.config['preprocessing']['sma_long_period']
        
        # Setup logging
        main_dir_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
        log_path = os.path.join(main_dir_path, self.config['storage']['logs_dir'], 'etf_preprocessor.log')
        self.scaler_dir = os.path.join(main_dir_path, self.config['storage']['scaler_dir'])

        self.logger = setup_logger(__name__, log_path)
 
        # Initialize scalers dictionary to store fitted transformers per feature type
        self.scalers = {}
    
    # =============================================================================
    # Missing Data Handling Methods
    # =============================================================================
    
    def preprocess_missing_data(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Handle missing values in ETF data using linear interpolation.
        
        This method applies interpolation only to ETF-specific columns (OHLCV) while
        preserving macroeconomic features unchanged. Column ordering is standardized
        according to configuration to ensure consistent downstream processing.
        
        Args:
            data: ETF data DataFrame containing only ETF columns (OHLCV format).
            
        Returns:
            Tuple of (preprocessed DataFrame with interpolated values, metadata 
            dictionary containing preprocessing statistics).
        
        Note:
            Linear interpolation is chosen for financial time series as it preserves
            the temporal structure better than forward-fill or mean imputation.
        """
        self.logger.info("Starting ETF data missing value preprocessing...")
        
        # Work on a copy to preserve original data integrity
        processed_data = data.copy()
        
        # Separate ETF and macro columns to apply different handling strategies
        etf_columns = [col for col in data.columns if any(f"{ticker}_" in col for ticker in self.etf_tickers)]
        macro_columns = [col for col in data.columns if col not in etf_columns]
        
        self.logger.info(f"Identified {len(etf_columns)} ETF columns and {len(macro_columns)} macroeconomic columns")
        
        # Apply linear interpolation only to ETF columns to preserve macro feature integrity
        if etf_columns:
            self.logger.info("Applying linear interpolation to ETF columns...")
            processed_data[etf_columns] = processed_data[etf_columns].interpolate(method='linear')
        
        # Reorder columns to ensure deterministic feature ordering for model input
        # First, get the ordered ETF tickers from config
        ordered_etf_tickers = self.etf_tickers
        
        # Define the order of sub-columns within each ETF
        etf_sub_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        
        # Create the ordered ETF columns list
        ordered_etf_cols = []
        for ticker in ordered_etf_tickers:
            # For each ticker, add its sub-columns in the specified order
            for sub_col in etf_sub_columns:
                col_name = f"{ticker}_{sub_col}"
                if col_name in processed_data.columns:
                    ordered_etf_cols.append(col_name)
        
        # Reorder the dataframe: ETF columns first (in specified order), then macro columns
        reordered_columns = ordered_etf_cols + macro_columns
        processed_data = processed_data[reordered_columns]
        
        # Prepare metadata
        metadata = {
            "original_shape": data.shape,
            "final_shape": processed_data.shape,
            "missing_values_before": data.isnull().sum().sum(),
            "missing_values_after": processed_data.isnull().sum().sum(),
            "etf_columns_processed": len(etf_columns),
            "macro_columns_untouched": len(macro_columns),
            "column_reordering_applied": True
        }
        
        self.logger.info(f"ETF data missing value preprocessing completed. Final shape: {processed_data.shape}")
        
        return processed_data, metadata

    def remove_all_empty_etf_rows(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Remove rows where all ETF columns are NaN, indicating non-trading days.
        
        This method identifies dates when no ETFs have trading data (e.g., weekends,
        holidays) and removes them entirely. This is distinct from handling partial
        missing data within trading days.
        
        Args:
            data: ETF data DataFrame with datetime index.
            
        Returns:
            Tuple of (filtered DataFrame with non-trading days removed, metadata 
            dictionary containing row removal statistics).
        
        Note:
            This operation should be performed after missing value interpolation
            to avoid removing rows that only have temporary gaps fillable by
            interpolation.
        """
        self.logger.info("Removing rows with all ETF columns empty (non-trading days)...")
        
        # Identify ETF columns to scope the filtering logic
        etf_columns = [col for col in data.columns if any(f"{ticker}_" in col for ticker in self.etf_tickers)]
        
        # Create a boolean mask: True if ALL etf_columns in that row are NaN
        all_etf_na_mask: pd.Series[bool] = data[etf_columns].isna().all(axis=1)
        # Count how many such rows exist
        num_rows_to_drop = all_etf_na_mask.sum()
        self.logger.info(f"Found {num_rows_to_drop} rows where all ETF columns are empty. Removing them...")
        
        # Drop the rows where the mask is True
        filtered_data = data[~all_etf_na_mask]
        self.logger.info(f"Shape after removing non-trading day rows: {filtered_data.shape}")
        
        # Prepare metadata
        metadata = {
            "original_shape": data.shape,
            "final_shape": filtered_data.shape,
            "rows_removed": num_rows_to_drop
        }
        
        return filtered_data, metadata

    # =============================================================================
    # Return Calculation Methods
    # =============================================================================
    
    def calculate_log_returns(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Transform price data to log returns for improved statistical properties.
        
        Log returns are computed as log(P_t / P_{t-1}) which provides symmetric
        returns and better statistical properties for modeling. Volume columns
        are preserved but aligned with OHLC valid ranges to maintain temporal
        consistency.
        
        Args:
            data: ETF data DataFrame with OHLCV columns.
            
        Returns:
            Tuple of (DataFrame with log returns replacing prices, metadata 
            dictionary listing processed tickers and columns).
        
        Note:
            The first row for each ticker will contain NaN after log return
            calculation due to the lag operation. Volume columns are set to
            NaN for rows preceding the first valid OHLC value to prevent
            look-ahead bias in downstream models.
        """
        self.logger.info("Calculating log returns for ETF OHLC columns...")
        
        # Create a copy of the data for processing
        processed_data = data.copy()
        
        # Identify ETF columns and separate OHLC from volume
        for ticker in self.etf_tickers:
            # Check if the ETF is present in the data
            ticker_cols = [col for col in data.columns if col.startswith(f"{ticker}_")]
            if not ticker_cols:
                continue  # Skip if this ticker is not in the data
            
            # Get OHLC columns for this ticker (excluding volume)
            ohlc_cols = [col for col in ticker_cols if col.endswith(('_Open', '_High', '_Low', '_Close'))]
            
            # Calculate log returns for OHLC columns
            for col in ohlc_cols:
                if col in processed_data.columns:
                    # Calculate log returns: log(P_t / P_{t-1})
                    processed_data[col] = np.log(processed_data[col] / processed_data[col].shift(1))
            
            # Get volume column for this ticker
            volume_col = f"{ticker}_Volume"
            if volume_col in processed_data.columns:
                # Find the first valid (non-NaN) row for OHLC columns after log return calculation
                first_valid_indices = []
                for ohlc_col in ohlc_cols:
                    if ohlc_col in processed_data.columns:
                        first_valid_idx = processed_data[ohlc_col].first_valid_index()
                        if first_valid_idx is not None:
                            first_valid_indices.append(first_valid_idx)
                
                if first_valid_indices:
                    # Use the earliest first valid index among all OHLC columns for this ticker
                    earliest_first_valid_idx = min(first_valid_indices)
                    
                    # Get the position of the earliest_first_valid_idx in the index
                    earliest_position = processed_data.index.get_loc(earliest_first_valid_idx)
                    
                    # Set all values before the earliest first valid index to NaN for volume column
                    # This ensures consistency: if OHLC columns start from a certain row, 
                    # volume should also be NaN before that row
                    if earliest_position > 0:  # Only if there are rows before the first valid index
                        processed_data.iloc[:earliest_position, processed_data.columns.get_loc(volume_col)] = np.nan
        
        # Prepare metadata
        metadata = {
            "tickers_processed": [ticker for ticker in self.etf_tickers 
                                  if any(col.startswith(f"{ticker}_") for col in data.columns)],
            "log_return_columns": [col for col in processed_data.columns if col in data.columns]
        }
        
        self.logger.info(f"Log returns calculated for {len(metadata['tickers_processed'])} tickers.")
        
        return processed_data, metadata

    # =============================================================================
    # Normalization Methods
    # =============================================================================
    
    def normalize_data(self, train_data: pd.DataFrame, val_data: pd.DataFrame, 
                       test_data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
        """
        Scale features to [0, 1] range using training-only fitted scalers.
        
        Each ETF's OHLC columns are normalized together as a group, while volume
        columns are normalized separately. This per-ETF, per-feature-type approach
        prevents scale differences between assets from dominating model learning.
        Crucially, scalers are fitted exclusively on training data to prevent
        data leakage into validation and test sets.
        
        Args:
            train_data: Training data DataFrame used to fit scalers.
            val_data: Validation data DataFrame to transform (optional).
            test_data: Test data DataFrame to transform (optional).
            
        Returns:
            Tuple of (normalized train, val, test DataFrames, metadata dictionary
            containing normalization configuration).
        
        Note:
            Scalers are persisted to disk via joblib for inference-time use.
            The normalization range is [0, 1] as configured for MinMaxScaler.
        """
        self.logger.info("Starting ETF data normalization...")
        
        # Identify ETF columns to scope normalization logic
        etf_columns = [col for col in train_data.columns if any(f"{ticker}_" in col for ticker in self.etf_tickers)]
        
        # Create a copy of the data for normalization
        normalized_train = train_data.copy()
        
        # Initialize scalers storage for each ETF
        self.scalers['ohlc'] = {}
        self.scalers['volume'] = {}
        
        # Normalize each ETF's OHLC columns together to preserve relative price relationships
        for ticker in self.etf_tickers:
            # Get OHLC columns for this specific ETF
            ticker_ohlc_cols = [col for col in etf_columns if col.startswith(f"{ticker}_") and col.endswith(('_Open', '_High', '_Low', '_Close'))]
            
            if ticker_ohlc_cols:
                scaler_ohlc = MinMaxScaler()
                flat_data = train_data[ticker_ohlc_cols].to_numpy().flatten().reshape(-1, 1)
                scaler_ohlc.fit(flat_data)
                
                normalized_train[ticker_ohlc_cols] = scaler_ohlc.fit_transform(flat_data).reshape(train_data[ticker_ohlc_cols].shape)
                
                # Store scaler for this ETF's OHLC
                self.scalers['ohlc'][ticker] = scaler_ohlc
                filename = os.path.join(self.scaler_dir, f"{ticker}.scaler")
                joblib.dump(scaler_ohlc, filename)
        
        # Normalize volume separately due to different scale and distribution characteristics
        for ticker in self.etf_tickers:
            # Get volume column for this specific ETF
            ticker_volume_col = [col for col in etf_columns if col == f"{ticker}_Volume"]
            
            if ticker_volume_col:
                scaler_volume = MinMaxScaler()
                scaler_volume.fit(train_data[ticker_volume_col])
                
                normalized_train[ticker_volume_col] = scaler_volume.transform(train_data[ticker_volume_col])
                
                # Store scaler for this ETF's volume
                self.scalers['volume'][ticker] = scaler_volume
        
        # Apply the fitted scalers to validation and test data
        normalized_val = val_data.copy() if val_data is not None else None
        if normalized_val is not None:
            # Apply OHLC scalers to validation data
            for ticker in self.etf_tickers:
                ticker_ohlc_cols = [col for col in etf_columns if col.startswith(f"{ticker}_") and col.endswith(('_Open', '_High', '_Low', '_Close'))]
                if ticker_ohlc_cols and ticker in self.scalers['ohlc']:
                    flat_data = val_data[ticker_ohlc_cols].to_numpy().flatten().reshape(-1, 1)
                    normalized_val[ticker_ohlc_cols] = self.scalers['ohlc'][ticker].transform(flat_data).reshape(val_data[ticker_ohlc_cols].shape)
            
            # Apply volume scalers to validation data
            for ticker in self.etf_tickers:
                ticker_volume_col = [col for col in etf_columns if col == f"{ticker}_Volume"]
                if ticker_volume_col and ticker in self.scalers['volume']:
                    normalized_val[ticker_volume_col] = self.scalers['volume'][ticker].transform(val_data[ticker_volume_col])
        
        normalized_test = test_data.copy() if test_data is not None else None
        if normalized_test is not None:
            # Apply OHLC scalers to test data
            for ticker in self.etf_tickers:
                ticker_ohlc_cols = [col for col in etf_columns if col.startswith(f"{ticker}_") and col.endswith(('_Open', '_High', '_Low', '_Close'))]
                if ticker_ohlc_cols and ticker in self.scalers['ohlc']:
                    flat_data = test_data[ticker_ohlc_cols].to_numpy().flatten().reshape(-1, 1)
                    normalized_test[ticker_ohlc_cols] = self.scalers['ohlc'][ticker].transform(flat_data).reshape(test_data[ticker_ohlc_cols].shape)
            
            # Apply volume scalers to test data
            for ticker in self.etf_tickers:
                ticker_volume_col = [col for col in etf_columns if col == f"{ticker}_Volume"]
                if ticker_volume_col and ticker in self.scalers['volume']:
                    normalized_test[ticker_volume_col] = self.scalers['volume'][ticker].transform(test_data[ticker_volume_col])
        
        # Prepare metadata
        metadata = {
            "tickers_normalized": self.etf_tickers,
            "normalization_method": "MinMaxScaler",
            "range": [0, 1],
            "per_etf_normalization": True,
        }
        
        self.logger.info(f"ETF data normalization completed for {len(self.etf_tickers)} ETFs with per-ETF normalization.")
        
        return normalized_train, normalized_val, normalized_test, metadata

    # =============================================================================
    # Feature Engineering Methods
    # =============================================================================
    
    def create_technical_indicators(self, data: pd.DataFrame, is_training_data: bool) -> Tuple[pd.DataFrame, Dict]:
        """
        Generate RSI and SMA technical indicators with per-indicator normalization.
        
        Technical indicators are computed per-ETF using configurable lookback
        periods. Each indicator type is scaled independently using MinMaxScaler
        to ensure consistent feature ranges across different indicators and ETFs.
        Scaler fitting behavior depends on the is_training_data flag to prevent
        look-ahead bias during inference.
        
        Args:
            data: ETF data DataFrame to create indicators for.
            is_training_data: Boolean flag indicating if this is training data.
                When True, scalers are fitted and stored; when False, existing
                scalers are used for transformation only.
        
        Returns:
            Tuple of (DataFrame with technical indicators appended, metadata 
            dictionary listing added columns and processing details).
        
        Note:
            RSI calculation uses the standard Wilder's smoothing method via
            rolling mean of gains/losses. SMA periods are configurable via
            config file parameters.
        """
        self.logger.info("Creating technical indicators...")

        # Create a copy of the data for feature engineering
        feature_data = data.copy()

        # Add technical indicators for each ETF
        for ticker in self.etf_tickers:
            # Check if the ETF is present in the data
            ticker_cols = [col for col in data.columns if col.startswith(f"{ticker}_")]
            if not ticker_cols:
                continue  # Skip if this ticker is not in the data

            # Get the close price column for this ticker
            close_col = f"{ticker}_Close"
            if close_col not in data.columns:
                continue  # Skip if close price is not available

            # Calculate RSI with configurable period
            delta = data[close_col].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=self.rsi_period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=self.rsi_period).mean()
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs))
            feature_data[f"{ticker}_RSI"] = rsi

            # Calculate SMA with configurable periods
            feature_data[f"{ticker}_SMA_{self.sma_long_period}"] = data[close_col].rolling(window=self.sma_long_period).mean()
            feature_data[f"{ticker}_SMA_{self.sma_short_period}"] = data[close_col].rolling(window=self.sma_short_period).mean()

        # Get the new indicator columns that were added
        new_indicator_cols = [col for col in feature_data.columns if col not in data.columns]

        # Normalize each technical indicator column per ETF
        for col in new_indicator_cols:
            # Extract indicator type and ticker from column name
            if '_RSI' in col:
                indicator_type = 'RSI'
                ticker = col.replace('_RSI', '')
            elif f'_SMA_{self.sma_long_period}' in col:
                indicator_type = f'SMA_{self.sma_long_period}'
                ticker = col.replace(f'_SMA_{self.sma_long_period}', '')
            elif f'_SMA_{self.sma_short_period}' in col:
                indicator_type = f'SMA_{self.sma_short_period}'
                ticker = col.replace(f'_SMA_{self.sma_short_period}', '')
            else:
                continue  # Skip if not a recognized indicator

            if is_training_data:
                # Training mode: fit scaler on current data and store it
                scaler = MinMaxScaler()
                scaler.fit(feature_data[[col]])
                feature_data[col] = scaler.transform(feature_data[[col]])

                # Store scaler in nested structure: self.scalers[indicator_type][ticker]
                if indicator_type not in self.scalers:
                    self.scalers[indicator_type] = {}
                self.scalers[indicator_type][ticker] = scaler
            else:
                # Inference mode: use existing scaler
                if (indicator_type in self.scalers and
                    ticker in self.scalers[indicator_type]):
                    feature_data[col] = self.scalers[indicator_type][ticker].transform(feature_data[[col]])
                else:
                    self.logger.warning(f"No scaler found for {indicator_type} of {ticker}. Using default scaling.")
                    continue

        # Reorder columns to group related features together for model interpretability
        # Define the order of sub-columns within each ETF
        etf_sub_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        indicator_columns = ['RSI', f'SMA_{self.sma_long_period}', f'SMA_{self.sma_short_period}']
        
        # Create the reordered columns list
        reordered_columns = []
        
        # Go through each ticker in the config order
        for ticker in self.etf_tickers:
            # Add ETF base columns (OHLCV) if they exist
            for sub_col in etf_sub_columns:
                col_name = f"{ticker}_{sub_col}"
                if col_name in feature_data.columns:
                    reordered_columns.append(col_name)
            
            # Add technical indicators for this ticker if they exist
            for indicator in indicator_columns:
                col_name = f"{ticker}_{indicator}"
                if col_name in feature_data.columns:
                    reordered_columns.append(col_name)
        
        # Add any remaining columns that aren't ETF-specific (like macro columns)
        for col in feature_data.columns:
            if col not in reordered_columns:
                reordered_columns.append(col)
        
        # Apply the reordering
        feature_data = feature_data[reordered_columns]

        # Prepare metadata
        metadata = {
            "technical_indicators_added": ["RSI", f"SMA_{self.sma_long_period}", f"SMA_{self.sma_short_period}"],
            "tickers_processed": [ticker for ticker in self.etf_tickers
                                  if any(col.startswith(f"{ticker}_Close") for col in data.columns)],
            "new_columns_added": new_indicator_cols,
            "scalers_stored": list(self.scalers.keys()) if is_training_data else None
        }

        self.logger.info(f"Technical indicators created for {len(metadata['tickers_processed'])} tickers.")

        return feature_data, metadata

    def create_cyclic_features(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Encode temporal features using sine/cosine transformations for cyclical continuity.
        
        Temporal features (day of year, month, day of week) are encoded as
        sine/cosine pairs to preserve cyclical continuity (e.g., December 31
        is adjacent to January 1). Features are normalized to [0, 1] range
        via arithmetic transformation for consistency with other normalized
        inputs.
        
        Args:
            data: Data DataFrame with datetime index.
            
        Returns:
            Tuple of (DataFrame with cyclic features prepended, metadata 
            dictionary listing created feature names).
        
        Note:
            Cyclic encoding avoids discontinuities inherent in ordinal encoding
            of periodic variables. The normalization (value + 1) / 2 maps the
            [-1, 1] trigonometric output to [0, 1] without requiring fitted
            scalers.
        """
        self.logger.info("Creating cyclic features...")
        
        # Create a copy of the data for feature engineering
        feature_data = data.copy()
        
        # Create cyclic features from datetime index
        if isinstance(data.index, pd.DatetimeIndex):
            # Day of year (sine/cosine)
            day_of_year = data.index.dayofyear
            feature_data['day_of_year_sin'] = np.sin(2 * np.pi * day_of_year / 365.25)
            feature_data['day_of_year_cos'] = np.cos(2 * np.pi * day_of_year / 365.25)
            
            # Month of year (sine/cosine)
            month = data.index.month
            feature_data['month_sin'] = np.sin(2 * np.pi * month / 12)
            feature_data['month_cos'] = np.cos(2 * np.pi * month / 12)
            
            # Day of week (sine/cosine)
            day_of_week = data.index.dayofweek
            feature_data['day_of_week_sin'] = np.sin(2 * np.pi * day_of_week / 7)
            feature_data['day_of_week_cos'] = np.cos(2 * np.pi * day_of_week / 7)
        
        # Normalize cyclic features using simple arithmetic: (value + 1) / 2
        # This transforms values from range [-1, 1] to [0, 1]
        cyclic_columns = ['day_of_year_sin', 'day_of_year_cos', 'month_sin', 'month_cos', 'day_of_week_sin', 'day_of_week_cos']
        for col in cyclic_columns:
            if col in feature_data.columns:
                feature_data[col] = (feature_data[col] + 1) / 2
        
        # Reorder columns to place cyclic features at the beginning for consistent feature ordering
        # Get all cyclic feature columns that were created
        created_cyclic_cols = [col for col in cyclic_columns if col in feature_data.columns]
        
        # Get remaining columns (excluding cyclic features)
        remaining_cols = [col for col in feature_data.columns if col not in created_cyclic_cols]
        
        # Reorder: cyclic features first, then all other columns
        reordered_columns = created_cyclic_cols + remaining_cols
        feature_data = feature_data[reordered_columns]
        
        # Prepare metadata
        metadata = {
            "cyclic_features_added": ["day_of_year_sin", "day_of_year_cos", 
                                      "month_sin", "month_cos",
                                      "day_of_week_sin", "day_of_week_cos"],
            "cyclic_features_normalized": ["day_of_year_sin", "day_of_year_cos", 
                                           "month_sin", "month_cos",
                                           "day_of_week_sin", "day_of_week_cos"]
        }
        
        self.logger.info(f"Cyclic features created: {metadata['cyclic_features_added']}")
        
        return feature_data, metadata

    def remove_incomplete_rows(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Clean dataset using two-tier logic: per-ETF NaN propagation and global row removal.
        
        This method applies granular cleaning: (1) For individual ETFs, if
        technical indicators cannot be computed due to insufficient history,
        only that ETF's data is set to NaN in affected rows. (2) For the
        dataset overall, rows where ALL ETFs lack data are removed entirely.
        This preserves partial information while eliminating completely
        uninformative samples.
        
        Args:
            data: ETF data DataFrame after feature engineering with technical
                indicators and cyclic features.
            
        Returns:
            Tuple of (cleaned DataFrame with incomplete rows handled, metadata 
            dictionary containing cleaning statistics).
        
        Note:
            This two-tier approach balances data retention with quality. Setting
            individual ETF data to NaN allows models to learn from partially
            available information, while removing fully empty rows prevents
            training on meaningless samples.
        """
        self.logger.info("Removing incomplete rows after feature engineering...")
        
        # Create a copy of the data for processing
        cleaned_data = data.copy()
        
        # Define the technical indicator names
        indicator_columns = ['RSI', f'SMA_{self.sma_long_period}', f'SMA_{self.sma_short_period}']
        
        # For ETF-specific handling: Set to NaN where technical indicators are missing for specific ETFs
        for ticker in self.etf_tickers:
            # Get all columns for this ticker (both original and technical indicators)
            ticker_cols = [col for col in cleaned_data.columns if col.startswith(f"{ticker}_")]
            
            # Get the technical indicator columns for this ticker specifically
            ticker_indicator_cols = [f"{ticker}_{indicator}" for indicator in indicator_columns 
                                     if f"{ticker}_{indicator}" in cleaned_data.columns]
            
            # If there are technical indicator columns for this ticker
            if ticker_indicator_cols:
                # Find rows where any of this ticker's technical indicators are NaN
                # This indicates insufficient historical data for feature engineering
                ticker_indicator_nan_mask = cleaned_data[ticker_indicator_cols].isna().any(axis=1)
                
                # Get the base ETF columns (Open, High, Low, Close, Volume) for this ticker
                base_etf_cols = [col for col in ticker_cols if col not in ticker_indicator_cols]
                
                # Set the base ETF data to NaN for rows where technical indicators are missing
                if base_etf_cols:
                    cleaned_data.loc[ticker_indicator_nan_mask, base_etf_cols] = np.nan
                    cleaned_data.loc[ticker_indicator_nan_mask, ticker_indicator_cols] = np.nan
        
        # For all-ETF handling: Remove rows where all ETF data is missing
        # Identify ETF columns (all columns that start with any of the ticker names)
        all_etf_cols = [col for col in cleaned_data.columns if any(col.startswith(f"{ticker}_") for ticker in self.etf_tickers)]
        
        # Create a mask for rows where all ETF columns are NaN
        all_etf_nan_mask = cleaned_data[all_etf_cols].isna().all(axis=1)
        
        # Count how many such rows exist
        num_rows_to_drop = all_etf_nan_mask.sum()
        self.logger.info(f"Found {num_rows_to_drop} rows where all ETF data is missing. Removing them...")
        
        # Remove the rows where the mask is True
        cleaned_data = cleaned_data[~all_etf_nan_mask]
        
        # Prepare metadata
        metadata = {
            "rows_removed_all_etf_data_missing": num_rows_to_drop,
            "original_shape": data.shape,
            "final_shape": cleaned_data.shape,
            "tickers_processed": self.etf_tickers
        }
        
        self.logger.info(f"Removed incomplete rows. Shape after cleaning: {cleaned_data.shape}")
        
        return cleaned_data, metadata