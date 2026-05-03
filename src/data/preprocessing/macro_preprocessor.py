# =============================================================================
# Imports & Configuration
# =============================================================================
"""
Macroeconomic Data Preprocessor

This module handles preprocessing of macroeconomic data including missing data
handling, normalization, and feature selection using LASSO regression. It ensures
proper separation of ETF and macroeconomic features to prevent data leakage during
model training pipelines.
"""

import gc  # Garbage collection for memory management during iterative LASSO training
import pandas as pd
import numpy as np
from typing import Tuple, Dict
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import Lasso

# Local Modules
# Extend system path to enable imports from project root - required for modular architecture
import os, sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))

from utils.setup_utils import load_config, setup_logger


# =============================================================================
# Class Definition: MacroPreprocessor
# =============================================================================
class MacroPreprocessor:
    """
    Preprocess macroeconomic data for machine learning pipelines.

    This class provides methods to handle missing values, normalize features using
    MinMaxScaler fitted only on training data, and perform feature selection via
    LASSO regression to identify the most predictive macroeconomic indicators.

    Note: All transformations are designed to prevent data leakage by fitting
    scalers and feature selectors exclusively on training data.
    """

    def __init__(self, config_path: str):
        """
        Initialize the MacroPreprocessor with configuration settings.

        Args:
            config_path: Path to the YAML/JSON configuration file containing
                preprocessing parameters and data paths.

        Note: Logger is initialized during construction to enable consistent
        logging across all preprocessing methods.
        """
        self.config = load_config(config_path)
        self.etf_tickers = self.config["etf_data"]["etf_tickers"]
        self.lasso_features_count = self.config["preprocessing"]["lasso_features_count"]
        self.lasso_alpha = self.config["preprocessing"]["lasso_alpha"]
        # Store key config values as instance variables for access across preprocessing methods

        # Setup logging
        # Construct log path relative to project root for consistent log file location
        main_dir_path = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
        )
        log_path = os.path.join(
            main_dir_path, self.config["storage"]["logs_dir"], "macro_preprocessor.log"
        )
        self.logger = setup_logger(__name__, log_path)

        # Initialize scalers dictionary to store fitted MinMaxScaler instances per feature
        # Enables consistent transformation of validation and test sets using training statistics
        self.scalers = {}

    def preprocess_missing_data(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Handle missing values in macroeconomic data using forward and backward fill.

        Applies imputation only to macroeconomic columns while preserving ETF columns
        unchanged to maintain separation of feature types. Uses config-defined indicator
        ordering to ensure consistent column arrangement across datasets.

        Args:
            data: Raw macroeconomic data DataFrame with mixed ETF and macro features.

        Returns:
            Tuple of (preprocessed DataFrame with imputed values, metadata dictionary
            containing preprocessing statistics and column information).

        Note: Forward fill is applied first to propagate known values forward in time,
        then backward fill handles any leading NaNs that forward fill cannot address.
        """
        self.logger.info("Starting macroeconomic data preprocessing...")

        # Create isolated copy to prevent unintended side effects on original data
        processed_data = data.copy()

        # Separate ETF and macro columns to apply imputation selectively
        # ETF columns are excluded because they represent target variables, not features
        etf_columns = [
            col for col in data.columns if any(f"{ticker}_" in col for ticker in self.etf_tickers)
        ]
        macro_columns = [col for col in data.columns if col not in etf_columns]

        self.logger.info(
            f"Identified {len(macro_columns)} macroeconomic columns and {len(etf_columns)} ETF columns"
        )

        # Apply forward fill then backward fill to macro columns only
        # This two-step approach ensures temporal consistency while handling edge cases
        if macro_columns:
            self.logger.info("Applying forward fill to macroeconomic data...")
            processed_data[macro_columns] = processed_data[macro_columns].ffill()
            processed_data[macro_columns] = processed_data[macro_columns].bfill()

        # Reorder macro columns according to config-defined indicator sequence
        ordered_macro_indicators = list(self.config["macro_data"]["indicators"].keys())
        indicator_order_map = {
            indicator: idx for idx, indicator in enumerate(ordered_macro_indicators)
        }

        # Build column list respecting config-defined indicator order
        sorted_macro_columns = []
        for indicator in ordered_macro_indicators:
            indicator_cols = [col for col in macro_columns if col.startswith(indicator)]
            for col in macro_columns:
                if col in indicator_cols and col not in sorted_macro_columns:
                    sorted_macro_columns.append(col)

        # Append any macro columns not explicitly defined in config to maintain completeness
        for col in macro_columns:
            if col not in sorted_macro_columns:
                sorted_macro_columns.append(col)

        # Reconstruct DataFrame with ETF columns first, then ordered macro columns
        # This ordering supports downstream pipeline expectations for feature grouping
        reordered_columns = etf_columns + sorted_macro_columns
        processed_data = processed_data[reordered_columns]

        # Compile metadata for auditability and pipeline monitoring
        metadata = {
            "original_shape": data.shape,
            "final_shape": processed_data.shape,
            "missing_values_before": data.isnull().sum().sum(),
            "missing_values_after": processed_data.isnull().sum().sum(),
            "macro_columns_processed": len(macro_columns),
            "etf_columns_untouched": len(etf_columns),
            "column_reordering_applied": True,
        }

        self.logger.info(
            f"Macroeconomic data preprocessing completed. Final shape: {processed_data.shape}"
        )

        return processed_data, metadata

    def normalize_data(
        self, train_data: pd.DataFrame, val_data: pd.DataFrame, test_data: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
        """
        Normalize macroeconomic features using MinMaxScaler fitted exclusively on training data.

        Each macroeconomic feature is scaled independently to the [0, 1] range to prevent
        features with larger magnitudes from dominating model learning. Fitting scalers
        only on training data prevents information leakage from validation or test sets.

        Args:
            train_data: Training dataset used to fit scaler parameters.
            val_data: Validation dataset to transform using training-derived scalers.
            test_data: Test dataset to transform using training-derived scalers.

        Returns:
            Tuple of (normalized train, val, test DataFrames, metadata dictionary
            documenting normalization parameters and applied features).

        Note: ETF columns are excluded from normalization as they represent target
        variables. Scalers are stored in self.scalers for potential inverse transforms.
        """
        self.logger.info("Starting macroeconomic data normalization...")

        # Identify macroeconomic columns by excluding ETF-labeled features
        etf_columns = [
            col
            for col in train_data.columns
            if any(f"{ticker}_" in col for ticker in self.etf_tickers)
        ]
        macro_columns = [col for col in train_data.columns if col not in etf_columns]

        # Create isolated copy to preserve original training data integrity
        normalized_train = train_data.copy()

        # Fit and transform each macro feature individually using dedicated scaler
        # Individual scaling prevents cross-feature contamination and enables feature-specific inverse transforms
        for col in macro_columns:
            scaler = MinMaxScaler()
            scaler.fit(train_data[[col]])  # Fit only on training data to prevent leakage

            normalized_train[col] = scaler.transform(train_data[[col]])
            self.scalers[col] = (
                scaler  # Persist scaler for consistent transformation of other splits
            )

        # Apply pre-fitted scalers to validation and test sets without refitting
        # This ensures all splits use identical scaling parameters derived from training data
        normalized_val = val_data.copy() if val_data is not None else None
        if normalized_val is not None:
            for col in macro_columns:
                if col in self.scalers:
                    normalized_val[col] = self.scalers[col].transform(val_data[[col]])

        normalized_test = test_data.copy() if test_data is not None else None
        if normalized_test is not None:
            for col in macro_columns:
                if col in self.scalers:
                    normalized_test[col] = self.scalers[col].transform(test_data[[col]])

        # Record normalization parameters for pipeline reproducibility and audit trails
        metadata = {
            "macro_columns_normalized": len(macro_columns),
            "normalization_method": "MinMaxScaler",
            "range": [0, 1],
            "individual_feature_normalization": True,
            "columns": macro_columns,
        }

        self.logger.info(
            f"Macroeconomic data normalization completed for {len(macro_columns)} features with individual normalization."
        )

        return normalized_train, normalized_val, normalized_test, metadata

    def feature_selection_lasso(
        self, train_data: pd.DataFrame, val_data: pd.DataFrame, test_data: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
        """
        Select top macroeconomic features using LASSO regression trained per ETF target.

        Trains independent LASSO models for each ETF's closing price to identify
        macroeconomic indicators with predictive power. Feature importances are
        averaged across all ETFs to select globally relevant features, reducing
        overfitting to any single target variable.

        Args:
            train_data: Training dataset for fitting LASSO models.
            val_data: Validation dataset to apply selected features (optional).
            test_data: Test dataset to apply selected features (optional).

        Returns:
            Tuple of (DataFrames with selected features for train/val/test, metadata
            dictionary containing selected features and their importance scores).

        Note: LASSO alpha and feature count are configured externally. Models are
        trained only on complete cases (rows without NaN in target) to ensure
        stable coefficient estimation.
        """
        self.logger.info("Starting LASSO feature selection...")

        # Isolate macroeconomic features by excluding ETF-labeled columns
        etf_columns = [
            col
            for col in train_data.columns
            if any(f"{ticker}_" in col for ticker in self.etf_tickers)
        ]
        macro_columns = [col for col in train_data.columns if col not in etf_columns]

        # Prepare feature matrix excluding ETF target columns for LASSO training
        X_train = train_data[macro_columns].copy()

        # Train separate LASSO model per ETF to capture diverse predictive relationships
        # Averaging importances across ETFs identifies robust, generalizable macro indicators
        feature_importances = {}

        for ticker in self.etf_tickers:
            close_col = f"{ticker}_Close"
            if close_col not in train_data.columns:
                continue  # Skip ETFs without available target data to avoid errors

            y_train = train_data[close_col]

            # Remove rows with missing target values to ensure stable LASSO fitting
            xy = pd.concat([X_train, y_train], axis=1)
            xy_nan_mask = xy[close_col].isna()
            xy = xy[~xy_nan_mask]

            X_train_inner = xy[macro_columns]
            y_train = xy[close_col]

            # Fit LASSO with configured alpha to induce sparsity and select relevant features
            # Use fixed random state for reproducible feature selection results
            lasso = Lasso(alpha=self.lasso_alpha, random_state=42)
            lasso.fit(X_train_inner, y_train)

            # Accumulate absolute coefficients as feature importance measures
            # Absolute values capture predictive strength regardless of direction
            for i, col in enumerate(macro_columns):
                if col not in feature_importances:
                    feature_importances[col] = []
                feature_importances[col].append(abs(lasso.coef_[i]))

            # Explicitly free memory after each iteration to handle large datasets
            del X_train_inner, y_train, xy
            gc.collect()

        # Average importance scores across all ETF models to identify globally predictive features
        avg_importances = {}
        for col, imp_list in feature_importances.items():
            avg_importances[col] = np.mean(imp_list)

        # Select top-N features by averaged importance to reduce dimensionality
        sorted_features = sorted(avg_importances.items(), key=lambda x: x[1], reverse=True)
        selected_features = [feature for feature, _ in sorted_features[: self.lasso_features_count]]

        self.logger.info(f"Selected top {len(selected_features)} features: {selected_features}")

        # Apply identical feature subset to all data splits to maintain consistency
        selected_train = train_data[selected_features].copy()
        selected_val = val_data[selected_features].copy() if val_data is not None else None
        selected_test = test_data[selected_features].copy() if test_data is not None else None

        # Document selection results for model interpretability and pipeline auditing
        metadata = {
            "selected_features": selected_features,
            "total_features_before": len(macro_columns),
            "selected_features_count": len(selected_features),
            "feature_importances": avg_importances,
            "lasso_alpha": self.lasso_alpha,
        }

        self.logger.info(
            f"LASSO feature selection completed. Selected {len(selected_features)} features."
        )

        return selected_train, selected_val, selected_test, metadata