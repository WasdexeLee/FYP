# =============================================================================
# Module: Basic LSTM Model Implementation with TensorFlow/Keras
# =============================================================================
"""
Baseline LSTM model for ETF stock price prediction.

This module implements a simple LSTM architecture with combined loss functions
for robust training on financial time series data. Supports multi-step (7-day)
forecasting with advanced training techniques including early stopping,
learning rate scheduling, and model checkpointing.

Key Features:
    - Combined Huber + MAE loss for outlier robustness
    - AdamW optimizer with weight decay regularization
    - Comprehensive evaluation metrics (scaled and unscaled)
    - Modular trainer class for easy integration

Note:
    Ensure all preprocessing scalers are saved in the configured scaler_dir
    for proper inverse transformation during evaluation.
"""

# =============================================================================
# Imports & Configuration
# =============================================================================
import os
import sys
from datetime import datetime
from typing import Dict
from pathlib import Path

import joblib
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from scipy import stats
from scipy.stats import spearmanr
import warnings

import tensorflow as tf
from tensorflow.keras import layers, callbacks
from tensorflow.keras.losses import Huber, MeanAbsoluteError, MeanSquaredError
from tensorflow.keras.optimizers import AdamW

# Add parent directory to path for relative imports to enable modular project structure.
_project_root: Path = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.append(str(_project_root))

from utils.setup_utils import setup_logger


# =============================================================================
# Custom Loss Functions
# =============================================================================
class CombinedLoss(tf.keras.losses.Loss):
    """
    Combined loss function blending Huber and MAE for robust training.

    This loss function weights Huber loss (70%) and MAE (30%) to balance
    outlier resistance with consistent gradient behavior across all error ranges.
    Huber loss provides smooth gradients for small errors while being less
    sensitive to outliers than pure MSE.

    Attributes:
        huber: Huber loss component with delta=1.0 for transition point
        mae: Mean Absolute Error component for linear penalty on large errors
        mse: Mean Squared Error (currently unused, available for future use)
    """

    def __init__(self, name: str = "combined_loss") -> None:
        """
        Initialize the combined loss function.

        Args:
            name: Identifier for the loss function in Keras logs
        """
        super().__init__(name=name)
        self.huber = Huber(delta=1.0)
        self.mae = MeanAbsoluteError()
        self.mse = MeanSquaredError()

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        """
        Compute the weighted combination of Huber and MAE losses.

        Args:
            y_true: Ground truth values
            y_pred: Model predictions

        Returns:
            Weighted loss value: 0.7 * Huber + 0.3 * MAE

        Note:
            The 70/30 weighting was empirically chosen to balance robustness
            to outliers (Huber) with consistent penalty across error magnitudes (MAE).
        """
        huber_loss = self.huber(y_true, y_pred)
        mae_loss = self.mae(y_true, y_pred)
        # mse_loss = self.mse(y_true, y_pred)  # Reserved for future experimentation

        # Weighted combination prioritizes Huber for outlier resistance while maintaining gradient stability.
        return 0.7 * huber_loss + 0.3 * mae_loss
        # return mse_loss  # Alternative: pure MSE for comparison studies


# =============================================================================
# Baseline LSTM Trainer Class
# =============================================================================
class LSTMTrainer:
    """
    Trainer class for baseline LSTM model on ETF price prediction tasks.

    This class encapsulates the complete training workflow including model
    construction, training with callbacks, evaluation with comprehensive metrics,
    and prediction generation. Designed for 7-day multi-output forecasting
    with support for multiple ETF symbols via separate scalers.

    Attributes:
        config: Dictionary containing all training and dataset configuration
        logger: Configured logger instance for training progress tracking
        model: Compiled Keras LSTM model instance
        scaler_dir: Path to directory containing fitted MinMaxScaler objects
        main_dir_path: Root directory path for project file operations
    """

    def __init__(self, config: Dict, enhanced_mode: str = None) -> None:
        """
        Initialize the LSTM trainer with configuration settings.

        Args:
            config: Training configuration dictionary containing:
                - storage: Paths for logs, models, and scalers
                - base_dataset: Timestep, input_size, output_size, batch_size
                - baseline_lstm: Model hyperparameters and training settings

        Note:
            Logger is configured to write to baseline_lstm.log in the
            configured logs directory. Ensure write permissions are set.
        """
        self.config = config

        current_file: Path = Path(__file__).resolve()
        self.main_dir_path: Path = current_file.parent.parent.parent

        # Configure logging with file handler for training persistence and audit trail.
        logs_dir = self.main_dir_path / self.config["storage"]["logs_dir"]
        self.logger = setup_logger(__name__, logs_dir / "lstm.log")

        # Path to directory containing pre-fitted feature scalers per ETF for consistent normalization.
        self.scaler_dir = self.main_dir_path / self.config["storage"]["scaler_dir"]

        self.enhanced_mode = enhanced_mode

        # Build and compile the model architecture upon initialization to ensure readiness.
        self.model = self._build_model()

        if not enhanced_mode:
            self.logger.info("Baseline LSTM Mode")
        elif enhanced_mode == "page_rank":
            self.logger.info("Enhanced Page Rank LSTM Mode")
        elif enhanced_mode == "hybrid":
            self.logger.info("Enhanced Hybrid LSTM Mode")

    def _build_model(self) -> tf.keras.Model:
        """
        Construct the baseline vanilla LSTM architecture for ETF prediction.

        Returns:
            Compiled Keras Sequential model with:
                - LSTM layer with configurable hidden units
                - Dropout regularization
                - Dense output layer for multi-step forecasting
                - AdamW optimizer with fixed learning rate
                - CombinedLoss for robust training

        Note:
            Model architecture is intentionally simple to establish a baseline.
            Consider adding bidirectional LSTM or attention mechanisms for
            improved performance in future iterations.
        """
        # Extract dataset configuration parameters to support flexible input dimensions.
        if not self.enhanced_mode:
            input_size = self.config["dataset"]["input_size"]
        elif self.enhanced_mode == "page_rank" or self.enhanced_mode == "hybrid":
            input_size = self.config["dataset"]["enhanced_input_size"]

        timestep = self.config["dataset"]["timestep"]
        output_size = self.config["dataset"]["output_size"]

        # Extract model hyperparameters for architectural flexibility.
        hidden_unit = self.config["lstm"]["hidden_unit"]
        dropout = self.config["lstm"]["dropout"]

        # Define sequential architecture: LSTM -> Dropout -> Dense output for temporal pattern learning.
        model = tf.keras.Sequential(
            [
                layers.Input(shape=(timestep, input_size)),
                layers.LSTM(hidden_unit),
                layers.Dropout(dropout),
                layers.Dense(output_size),
            ]
        )

        # Configure AdamW optimizer with weight decay for regularization to prevent overfitting.
        initial_lr = self.config["lstm"]["initial_lr"]
        weight_decay = self.config["lstm"]["weight_decay"]

        optimizer = AdamW(
            learning_rate=initial_lr,
            weight_decay=weight_decay,
        )

        # Compile with custom loss and standard regression metrics for comprehensive monitoring.
        model.compile(
            optimizer=optimizer,
            loss=CombinedLoss(),
            metrics=["mae", "mse"],
        )

        self.logger.info("ETF LSTM model built successfully")
        return model

    def train(self, train_data, val_data) -> Dict:
        """
        Train the LSTM model with advanced regularization techniques.

        Implements early stopping, learning rate reduction on plateau, and
        model checkpointing to prevent overfitting and preserve best weights.

        Args:
            train_data: tf.data.Dataset for training batches
            val_data: tf.data.Dataset for validation monitoring

        Returns:
            Dictionary containing:
                - history: Training history object with loss/metric trajectories
                - epochs_trained: Actual number of epochs completed

        Note:
            Model checkpoints are saved with timestamped filenames in the
            configured models_dir. Best weights are automatically restored
            after early stopping triggers.
        """
        # Extract callback configuration parameters for adaptive training control.
        early_stopping_patience = self.config["lstm"]["early_stopping_patience"]
        reduce_lr_factor = self.config["lstm"]["reduce_lr_factor"]
        reduce_lr_patience = self.config["lstm"]["reduce_lr_patience"]

        # Configure callbacks for training regularization and model persistence to optimize convergence.
        callbacks_list = [
            callbacks.EarlyStopping(
                monitor="val_loss",
                patience=early_stopping_patience,
                restore_best_weights=True,
            ),
            callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=reduce_lr_factor,
                patience=reduce_lr_patience,
            ),
        ]

        # Setup model checkpoint directory with timestamped filename for version control.
        if not self.enhanced_mode:
            models_dir = self.main_dir_path / self.config["storage"]["models_dir"]["base_lstm"]
        elif self.enhanced_mode == "page_rank":
            models_dir = self.main_dir_path / self.config["storage"]["models_dir"]["e_pr_lstm"]
        elif self.enhanced_mode == "hybrid":
            models_dir = self.main_dir_path / self.config["storage"]["models_dir"]["e_hyb_lstm"]

        models_dir.mkdir(parents=True, exist_ok=True)

        curr_time = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")

        checkpoint = callbacks.ModelCheckpoint(
            filepath=os.path.join(models_dir, f"{curr_time}.h5"),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            save_weights_only=False,
        )
        callbacks_list.append(checkpoint)

        # Extract training loop parameters for batch processing configuration.
        epochs = self.config["lstm"]["epochs"]
        batch_size = self.config["dataset"]["batch_size"]

        self.logger.info(f"Starting training LSTM for {epochs} epochs")

        # Prepare batched datasets for efficient memory utilization during training.
        train_dataset = train_data.batch(batch_size)
        val_dataset = val_data.batch(batch_size)

        # Execute training loop with configured callbacks for automated optimization.
        history = self.model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=epochs,
            callbacks=callbacks_list,
            verbose=1,
        )

        self.logger.info("LSTM training completed")

        return {
            "history": history.history,
            "epochs_trained": len(history.history["loss"]),
        }

    def evaluate(self, test_input, test_output) -> Dict:
        """
        Evaluate model performance on log return forecasts with academic-backed metrics.

        All metrics are computed in log return space (standard in financial ML literature).
        Optional price-space conversion available if initial prices are provided.

        Args:
            test_input: Input features for evaluation (numpy array or tensor)
            test_output: Ground truth log returns with scaler identifier column

        Returns:
            Dictionary containing:
                - Core accuracy: mae_return, rmse_return, directional_accuracy
                - Relative performance: theils_u, information_coefficient
                - Statistical rigor: diebold_mariano_pval, calibration_slope
                - Strategy relevance: sharpe_ratio_predicted, sharpe_ratio_actual
                - Multi-step analysis: per_day_mae, decay_ratio
                - Training alignment: custom_loss_value

        Academic References:
            - Gu, Kelly, Xiu (2020). "Empirical Asset Pricing via Machine Learning". JFE.
            - Diebold & Mariano (1995). "Comparing Predictive Accuracy". JBE&S.
            - Grinold & Kahn (1999). "Active Portfolio Management".
            - Hyndman & Athanasopoulos (2018). "Forecasting: Principles and Practice".
        """

        warnings.filterwarnings("ignore", category=RuntimeWarning)  # Suppress log(0) warnings in financial calculations.

        test_batch_size = self.config["dataset"]["test_batch_size"]
        self.logger.info("Evaluating LSTM model on log return forecasts")

        # =============================================================================
        # 1. Prepare Data: Remove scaler identifier, get predictions
        # =============================================================================
        clean_test_output = test_output.drop(
            test_output.columns[-1], axis=1
        ).to_numpy()  # Log returns
        test_dataset = tf.data.Dataset.from_tensor_slices((test_input, clean_test_output)).batch(
            test_batch_size
        )

        # Get predictions ONCE (scaled log returns) to avoid redundant computation.
        y_pred_scaled = self.model.predict(test_dataset, verbose=0)
        y_true_scaled = clean_test_output

        # Inverse transform to log return space (NOT prices) for metric consistency with financial literature.
        # scalers_dict = self._load_scalers()
        scalers_dict = {}
        for scaler_file in os.listdir(self.scaler_dir):
            if scaler_file.endswith(".scaler"):
                scaler_name = scaler_file.replace(".scaler", "")
                scaler_full_path = os.path.join(self.scaler_dir, scaler_file)
                scaler_obj: MinMaxScaler = joblib.load(scaler_full_path)
                scalers_dict[scaler_name] = scaler_obj

        y_true_return, y_pred_return = [], []

        for idx, row in test_output.iterrows():
            scaler_key = row.iloc[-1]
            scaler = scalers_dict[scaler_key]

            # Inverse transform: scaled → log returns to restore original financial scale.
            true_ret = scaler.inverse_transform(y_true_scaled[idx : idx + 1]).flatten()
            pred_ret = scaler.inverse_transform(y_pred_scaled[idx : idx + 1]).flatten()

            y_true_return.append(true_ret)
            y_pred_return.append(pred_ret)

        y_true_return = np.array(y_true_return)  # Shape: (n_samples, 7)
        y_pred_return = np.array(y_pred_return)
        n_samples, horizon = y_true_return.shape  # horizon = 7

        if not self.enhanced_mode:
            np.save(self.main_dir_path / "models/base_lstm/pred.npy", y_pred_return)
        else:
            y_base_pred_return = np.load(self.main_dir_path / "models/base_lstm/pred.npy")

        # =============================================================================
        # 2. Core Accuracy Metrics (Log Return Space)
        # =============================================================================
        # MAE: Average absolute return error (Gu et al., 2020) for interpretable error magnitude.
        mae_return = np.mean(np.abs(y_true_return - y_pred_return))

        # RMSE: Penalizes large return errors (Hyndman & Athanasopoulos, 2018) for risk-sensitive evaluation.
        rmse_return = np.sqrt(np.mean((y_true_return - y_pred_return) ** 2))

        # Directional Accuracy: % correct sign predictions (Leung et al., 2000) for trading signal relevance.
        directional_accuracy = np.mean(np.sign(y_true_return) == np.sign(y_pred_return))

        # Custom loss value (aligned with training objective) for consistency between training and evaluation.
        huber = tf.keras.losses.Huber(delta=1.0)
        mae_loss_fn = tf.keras.losses.MeanAbsoluteError()
        huber_val = huber(y_true_scaled, y_pred_scaled).numpy()
        mae_val = mae_loss_fn(y_true_scaled, y_pred_scaled).numpy()
        custom_loss = 0.7 * huber_val + 0.3 * mae_val

        # Information Coefficient: Spearman rank correlation (Grinold & Kahn, 1999)
        # Measures monotonic relationship; robust to outliers for ranking-based strategy assessment.
        ic_values = []
        for t in range(horizon):
            rho, _ = spearmanr(y_true_return[:, t], y_pred_return[:, t])
            ic_values.append(rho if not np.isnan(rho) else 0.0)
        information_coefficient = np.mean(ic_values)

        # =============================================================================
        # 4. Statistical Rigor Metrics
        # =============================================================================
        # Diebold-Mariano Test: Is forecast accuracy difference significant?
        # Compares squared errors against naive baseline (zero forecast) for statistical validation.
        if not self.enhanced_mode:
            dm_pval = None
        else:
            dm_pval = self._diebold_mariano_test(
                y_true_return, y_base_pred_return, y_pred_return, horizon=horizon
            )

        # Calibration Slope: Regression of actual on predicted returns
        # Slope ≈ 1: well-calibrated; <1: overconfident; >1: underconfident
        # (Gneiting & Katzfuss, 2014) for forecast reliability assessment.
        y_true_flat = y_true_return.flatten()
        y_pred_flat = y_pred_return.flatten()
        mask = ~np.isnan(y_true_flat) & ~np.isnan(y_pred_flat)

        if np.sum(mask) > 2:
            slope, intercept, _, _, _ = stats.linregress(y_pred_flat[mask], y_true_flat[mask])
            calibration_slope = slope
        else:
            calibration_slope = np.nan
        # =============================================================================
        # 6. Multi-Step Horizon Analysis
        # =============================================================================
        # Per-day MAE: Diagnose accuracy decay across 7-day horizon for temporal performance profiling.
        per_day_mae = [
            np.mean(np.abs(y_true_return[:, t] - y_pred_return[:, t])) for t in range(horizon)
        ]

        # Decay ratio: How much does error grow from day 1 to day 7? For horizon reliability assessment.
        decay_ratio = per_day_mae[-1] / per_day_mae[0] if per_day_mae[0] > 1e-8 else np.inf

        # Horizon-weighted MAE: Weight near-term predictions more heavily
        # (common in trading: day 1 prediction more valuable than day 7) for business-aligned evaluation.
        weights = np.array([7, 6, 5, 4, 3, 2, 1])  # Linear decay weights
        weights = weights / np.sum(weights)  # Normalize
        weighted_mae = np.sum([per_day_mae[t] * weights[t] for t in range(horizon)])

        # =============================================================================
        # 9. Return Comprehensive Metrics Dictionary
        # =============================================================================
        return {
            # Training-aligned metric for consistency with optimization objective.
            "custom_loss": float(custom_loss),
            # Core accuracy (log return space) ⭐ PRIMARY for financial forecasting assessment.
            "mae_return": float(mae_return),
            "rmse_return": float(rmse_return),
            "directional_accuracy": float(directional_accuracy),
            # Relative performance for ranking-based strategy evaluation.
            "information_coefficient": float(information_coefficient),
            # Statistical rigor for academic validation of forecast significance.
            "diebold_mariano_pval": dm_pval if dm_pval is not None else None,
            "calibration_slope": (
                float(calibration_slope) if not np.isnan(calibration_slope) else None
            ),
            # Multi-step analysis for temporal performance characterization.
            "per_day_mae": [float(x) for x in per_day_mae],
            "decay_ratio": float(decay_ratio) if not np.isinf(decay_ratio) else None,
            "weighted_mae": float(weighted_mae),
        }

    def _diebold_mariano_test(
        self,
        y_true: np.ndarray,
        y_pred_baseline: np.ndarray,
        y_pred_enhanced: np.ndarray,
        horizon: int = 7,
    ) -> dict:
        """
        Diebold-Mariano test comparing Baseline LSTM vs Enhanced LSTM.

        Args:
            y_true: Ground truth log returns, shape (n_samples, horizon)
            y_pred_baseline: Baseline LSTM predictions, same shape
            y_pred_enhanced: Enhanced LSTM predictions, same shape
            horizon: Forecast horizon (for autocorrelation adjustment)

        Returns:
            Dictionary with dm_statistic, p_value, and interpretation
        """
        # Flatten across samples & horizon for pooled test to increase statistical power.
        y_true_flat = y_true.flatten()
        y_base_flat = y_pred_baseline.flatten()
        y_enh_flat = y_pred_enhanced.flatten()

        # Remove NaN/inf to ensure numerical stability in statistical computations.
        mask = np.isfinite(y_true_flat) & np.isfinite(y_base_flat) & np.isfinite(y_enh_flat)
        y_true_c = y_true_flat[mask]
        y_base_c = y_base_flat[mask]
        y_enh_c = y_enh_flat[mask]

        if len(y_true_c) < 10:
            return {"dm_statistic": np.nan, "p_value": np.nan, "better_model": "insufficient_data"}

        # =============================================================================
        # Loss Differential: d = Loss_Baseline - Loss_Enhanced
        # =============================================================================
        loss_baseline = (y_true_c - y_base_c) ** 2
        loss_enhanced = (y_true_c - y_enh_c) ** 2
        d = loss_baseline - loss_enhanced  # d > 0 → Enhanced wins; d < 0 → Baseline wins

        d_bar = np.mean(d)
        T = len(d)

        if np.abs(d_bar) < 1e-10:
            return {"dm_statistic": 0.0, "p_value": 1.0, "better_model": "tie"}

        # =============================================================================
        # HAC Variance Estimation (Newey-West / Bartlett weights)
        # =============================================================================
        # Adjust for autocorrelation in forecast errors using heteroskedasticity-consistent estimation.
        max_lag = min(horizon, T // 4)
        gamma_0 = np.var(d)
        gamma_sum = 0.0
        for h in range(1, max_lag + 1):
            if T - h > 0:
                gamma_h = np.cov(d[:-h], d[h:])[0, 1]
                if np.isfinite(gamma_h):
                    gamma_sum += (1 - h / (max_lag + 1)) * gamma_h

        lr_var = gamma_0 + 2 * gamma_sum
        if lr_var <= 1e-10:
            return {"dm_statistic": np.nan, "p_value": np.nan, "better_model": "zero_variance"}

        # =============================================================================
        # DM Statistic & p-value
        # =============================================================================
        dm_stat = d_bar / np.sqrt(lr_var / T)
        p_value = 2 * (1 - stats.norm.cdf(np.abs(dm_stat)))

        # Determine winner based on statistical significance threshold.
        if p_value < 0.05:
            winner = "Enhanced LSTM" if d_bar > 0 else "Baseline LSTM"
        else:
            winner = "No significant difference"

        return {
            "dm_statistic": float(dm_stat),
            "p_value": float(p_value),
            "better_model": winner,
            "mean_loss_diff": float(d_bar),  # Positive = Enhanced better
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Generate predictions for input feature sequences.

        Args:
            X: Input features with shape (batch_size, timesteps, features)
               Must be preprocessed with same scaling as training data

        Returns:
            Predictions with shape (batch_size, output_horizon)
            Values remain in scaled space; apply inverse_transform for
            original units using appropriate ETF scaler

        Note:
            Ensure input data uses the same timestep window and feature
            ordering as used during model training.
        """
        return self.model.predict(X)

    def get_model_summary(self) -> None:
        """
        Print detailed model architecture summary to stdout.

        Displays layer types, output shapes, and parameter counts for
        model inspection and documentation purposes.
        """
        self.model.summary()