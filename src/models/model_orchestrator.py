# =============================================================================
# Imports & Configuration
# =============================================================================
"""
Model Orchestrator module for coordinating ETF prediction model training and evaluation.

This module provides a unified interface for loading data, initializing models,
training, and evaluating ETF prediction systems. It supports multiple model
architectures through a pluggable trainer interface.
"""

import gc
import argparse
import os
import sys
from typing import Tuple, Dict
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

# Project root resolution ensures consistent path handling across different execution contexts.
_project_root: Path = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.append(str(_project_root))

from utils.setup_utils import load_config, setup_logger
from models.lstm import LSTMTrainer
from models.tpa_lstm import TPALSTMTrainer


# =============================================================================
# ModelOrchestrator Class
# =============================================================================
class ModelOrchestrator:
    """
    Coordinates the complete workflow for training and evaluating ETF prediction models.

    This class manages configuration loading, data preprocessing, model initialization,
    training execution, and result aggregation. It serves as the central entry point
    for running different model architectures with consistent logging and error handling.

    Args:
        config_path: Path to the YAML/JSON configuration file containing hyperparameters.
        model_type: Identifier for the model architecture to instantiate.

    Note:
        Ensure configuration file contains all required sections: 'storage',
        'base_dataset', and model-specific parameters.
    """

    def __init__(self, config_path: str, model_type: str):
        """
        Initialize orchestrator with configuration and model selection.

        Args:
            config_path: Absolute or relative path to configuration file.
            model_type: Model architecture identifier ('baseline_lstm', 'baseline_tpa_lstm').
        """
        self.config_path = config_path
        self.model_type = model_type
        self.config = load_config(config_path)

        # Compute project root to resolve relative paths consistently across environments.
        current_file: Path = Path(__file__).resolve()
        self.main_dir_path: Path = current_file.parent.parent.parent

        input_dir = self.config["storage"]["input_dir"]
        output_dir = self.config["storage"]["output_dir"]

        # Route to appropriate dataset variants based on model enhancement type for feature compatibility.
        if self.model_type.lower() in ["base_lstm", "base_tpa_lstm"]:
            self.train_input_path = self.main_dir_path / input_dir / "train_orig.csv"
            self.train_output_path = self.main_dir_path / output_dir / "train_orig.csv"
            self.val_input_path = self.main_dir_path / input_dir / "val_orig.csv"
            self.val_output_path = self.main_dir_path / output_dir / "val_orig.csv"
            self.test_input_path = self.main_dir_path / input_dir / "test_orig.csv"
            self.test_output_path = self.main_dir_path / output_dir / "test_orig.csv"

        elif self.model_type.lower() in ["enhanced_pr_lstm", "enhanced_pr_tpa_lstm"]:
            self.train_input_path = self.main_dir_path / input_dir / "train_pr.csv"
            self.train_output_path = self.main_dir_path / output_dir / "train_pr.csv"
            self.val_input_path = self.main_dir_path / input_dir / "val_pr.csv"
            self.val_output_path = self.main_dir_path / output_dir / "val_pr.csv"
            self.test_input_path = self.main_dir_path / input_dir / "test_pr.csv"
            self.test_output_path = self.main_dir_path / output_dir / "test_pr.csv"

        elif self.model_type.lower() in ["enhanced_hyb_lstm", "enhanced_hyb_tpa_lstm"]:
            self.train_input_path = self.main_dir_path / input_dir / "train_hyb.csv"
            self.train_output_path = self.main_dir_path / output_dir / "train_hyb.csv"
            self.val_input_path = self.main_dir_path / input_dir / "val_hyb.csv"
            self.val_output_path = self.main_dir_path / output_dir / "val_hyb.csv"
            self.test_input_path = self.main_dir_path / input_dir / "test_hyb.csv"
            self.test_output_path = self.main_dir_path / output_dir / "test_hyb.csv"

        # Configure persistent logging to capture training progress and diagnostics for later analysis.
        logs_dir = self.main_dir_path / self.config["storage"]["logs_dir"]
        self.logger = setup_logger(__name__, logs_dir / "model_orchestrator.log")

    def load_and_transform_data(
        self,
    ) -> Tuple[tf.data.Dataset, tf.data.Dataset, np.ndarray, np.ndarray]:
        """
        Load CSV datasets and transform them into model-ready formats.

        Training and validation data are converted to tf.data.Dataset for efficient
        batching and prefetching during training. Test data remains as NumPy arrays
        to support direct evaluation without TensorFlow pipeline overhead.

        Returns:
            Tuple containing:
                - train_dataset: tf.data.Dataset for training batches.
                - val_dataset: tf.data.Dataset for validation batches.
                - test_input: NumPy array of reshaped test features.
                - test_output: DataFrame or array of test targets.

        Note:
            Reshaping assumes input features represent flattened time-series data
            that must be reconstructed into (timesteps, features) format.
        """
        self.logger.info("Loading and transforming datasets...")

        # Skip header rows during numeric array loading to prevent parsing errors.
        X_train = np.loadtxt(self.train_input_path, delimiter=",", skiprows=1)
        # Output files contain mixed types; use genfromtxt for safe string-to-float conversion.
        data = np.genfromtxt(self.train_output_path, delimiter=",", skip_header=1, dtype=str)
        y_train = data[:, :-1].astype(float)
        X_val = np.loadtxt(self.val_input_path, delimiter=",", skiprows=1)
        data = np.genfromtxt(self.val_output_path, delimiter=",", skip_header=1, dtype=str)
        y_val = data[:, :-1].astype(float)
        X_test = np.loadtxt(self.test_input_path, delimiter=",", skiprows=1)
        y_test = pd.read_csv(self.test_output_path)

        self.logger.info(
            f"Loaded input datasets - Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}"
        )
        self.logger.info(
            f"Loaded output datasets - Train: {y_train.shape}, Val: {y_val.shape}, Test: {y_test.shape}"
        )

        # Extract temporal structure parameters from configuration to guide tensor reshaping.
        timestep = self.config["dataset"]["timestep"]
        ori_input_size = self.config["dataset"]["ori_input_size"]

        # Enhanced models include additional engineered features; adjust dimensionality accordingly.
        if self.model_type.lower() in ["base_lstm", "base_tpa_lstm"]:
            input_size = self.config["dataset"]["input_size"]
        else:
            input_size = self.config["dataset"]["enhanced_input_size"]
            ori_input_size += 1

        self.logger.info(
            f"Reshaping data: timesteps={timestep}, features_per_timestep={input_size}"
        )

        # Reconstruct 3D tensor structure expected by recurrent layers: (samples, timesteps, features).
        X_train_reshaped = X_train.reshape(X_train.shape[0], timestep, ori_input_size)
        X_val_reshaped = X_val.reshape(X_val.shape[0], timestep, ori_input_size)
        X_test_reshaped = X_test.reshape(X_test.shape[0], timestep, ori_input_size)

        # Remove initial metadata columns that do not contribute predictive signal to the model.
        remove_indices = [0, 1, 2, 3, 4, 5]
        X_train_reshaped = np.delete(X_train_reshaped, remove_indices, axis=2)
        X_val_reshaped = np.delete(X_val_reshaped, remove_indices, axis=2)
        X_test_reshaped = np.delete(X_test_reshaped, remove_indices, axis=2)

        # Convert to TensorFlow datasets to enable efficient batching, prefetching, and memory management.
        train_dataset = tf.data.Dataset.from_tensor_slices((X_train_reshaped, y_train))
        val_dataset = tf.data.Dataset.from_tensor_slices((X_val_reshaped, y_val))

        self.logger.info(f"Dataset transformation completed:")
        self.logger.info(f"Train dataset: {X_train_reshaped.shape} -> tf.data.Dataset")
        self.logger.info(f"Val dataset: {X_val_reshaped.shape} -> tf.data.Dataset")
        self.logger.info(f"Test input: {X_test_reshaped.shape}, Test output: {y_test.shape}")

        return train_dataset, val_dataset, X_test_reshaped, y_test

    def run_model_training(self) -> Dict:
        """
        Execute the end-to-end training and evaluation pipeline.

        This method orchestrates data loading, model instantiation, training
        execution, and final evaluation. Results are aggregated into a structured
        dictionary for downstream reporting or hyperparameter tuning.

        Returns:
            Dictionary containing:
                - train_results: Metrics and artifacts from training phase.
                - eval_results: Performance metrics on held-out test set.
                - model_type: Identifier of the executed model architecture.

        Note:
            Training and evaluation use separate data splits to prevent leakage.
            Ensure configuration specifies appropriate batch sizes and epochs.
        """
        self.logger.info(f"Starting model training pipeline for {self.model_type}")

        # Apply identical preprocessing to all splits to maintain distributional consistency.
        train_dataset, val_dataset, test_input, test_output = self.load_and_transform_data()

        # Factory pattern enables architecture-agnostic orchestration and easy extension.
        if self.model_type.lower() == "base_lstm":
            trainer = LSTMTrainer(self.config)
            self.logger.info("Initialized Baseline LSTM trainer")
        elif self.model_type.lower() == "base_tpa_lstm":
            trainer = TPALSTMTrainer(self.config)
            self.logger.info("Initialized Baseline TPA-LSTM trainer")

        elif self.model_type.lower() == "enhanced_pr_lstm":
            trainer = LSTMTrainer(self.config, "page_rank")
            self.logger.info("Initialized Page Rank Enhanced LSTM trainer")
        elif self.model_type.lower() == "enhanced_pr_tpa_lstm":
            trainer = TPALSTMTrainer(self.config, "page_rank")
            self.logger.info("Initialized Page Rank Enhanced TPA-LSTM trainer")

        elif self.model_type.lower() == "enhanced_hyb_lstm":
            trainer = LSTMTrainer(self.config, "hybrid")
            self.logger.info("Initialized Hybrid Enhanced LSTM trainer")
        elif self.model_type.lower() == "enhanced_hyb_tpa_lstm":
            trainer = TPALSTMTrainer(self.config, "hybrid")
            self.logger.info("Initialized Hybrid Enhanced TPA-LSTM trainer")

        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

        # Training progress and metrics are logged internally by the trainer implementation.
        self.logger.info("Starting model training...")
        train_results = trainer.train(train_dataset, val_dataset)

        # Evaluate on unseen test data to obtain unbiased performance estimates.
        eval_results = trainer.evaluate(test_input, test_output)

        self.logger.info(f"Model training and evaluation completed for {self.model_type}")

        results = {
            "train_results": train_results,
            "eval_results": eval_results,
            "model_type": self.model_type,
        }

        return results


# =============================================================================
# Command-Line Interface
# =============================================================================
def main():
    """
    Entry point for command-line execution of the training pipeline.

    Parses arguments for configuration path and model selection, validates inputs,
    and invokes the ModelOrchestrator. Designed for integration with job schedulers
    or manual experimentation via terminal.
    """
    parser = argparse.ArgumentParser(description="Run the model training pipeline")
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        required=True,
        help="Path to the configuration file (no default - must be provided).",
    )
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        required=True,
        choices=[
            "base_lstm",
            "base_tpa_lstm",
            "enhanced_pr_lstm",
            "enhanced_hyb_lstm",
            "enhanced_pr_tpa_lstm",
            "enhanced_hyb_tpa_lstm",
        ],
        help="Type of model to run (base_lstm, base_tpa_lstm, enhanced_pr_lstm, enhanced_hyb_lstm, enhanced_pr_tpa_lstm, enhanced_hyb_tpa_lstm).",
    )

    args = parser.parse_args()

    # Validate required arguments early to provide clear feedback to users.
    if not args.config:
        parser.error("Config path is required. Please provide --config/-c argument.")

    if args.model not in [
        "base_lstm",
        "base_tpa_lstm",
        "enhanced_pr_lstm",
        "enhanced_hyb_lstm",
        "enhanced_pr_tpa_lstm",
        "enhanced_hyb_tpa_lstm",
    ]:
        parser.error(
            "Invalid model type. Please choose from: base_lstm, base_tpa_lstm, enhanced_pr_lstm, enhanced_hyb_lstm, enhanced_pr_tpa_lstm, enhanced_hyb_tpa_lstm"
        )

    # Resolve configuration path relative to working directory for flexible deployment.
    abs_config_path = os.path.join(os.path.abspath("."), args.config)

    # Fail fast with descriptive error if configuration file is missing.
    if not os.path.exists(abs_config_path):
        raise FileNotFoundError(f"Configuration file not found: {abs_config_path}")

    orchestrator = ModelOrchestrator(abs_config_path, args.model)
    results = orchestrator.run_model_training()

    print(f"Model training completed successfully for {args.model}!")
    print(f"Evaluation Results: {results['eval_results']}")

    # Release GPU memory explicitly to support sequential model runs in shared environments.
    gc.collect()


if __name__ == "__main__":
    main()