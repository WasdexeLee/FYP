# =============================================================================
# MODULE: Temporal Pattern Attention (TPA) LSTM Model Implementation
# =============================================================================
"""
Temporal Pattern Attention (TPA) LSTM Model Implementation with TensorFlow/Keras.

This module implements a baseline TPA-LSTM architecture for multi-step ETF price
prediction. The model combines LSTM encoders with variable-level attention mechanisms
to capture temporal dependencies and cross-feature relationships in financial time
series data.

Key features:
- Multi-variable input processing with per-feature convolutional pattern extraction
- Additive attention mechanism for variable-level feature weighting
- Combined Huber+MAE loss for robust training against financial data outliers
- Support for 7-day multi-output prediction horizon
- Integrated scaling/unscaling for interpretable evaluation metrics

Note: This implementation follows the baseline architecture from the TPA-LSTM paper
with adaptations for ETF prediction tasks.
"""

import os
import sys
from typing import Dict
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from scipy import stats
from scipy.stats import spearmanr
import warnings

import tensorflow as tf
from tensorflow.keras import layers, callbacks
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.losses import Huber, MeanAbsoluteError

_project_root: Path = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.append(str(_project_root))

from utils.setup_utils import setup_logger


# =============================================================================
# CUSTOM LOSS FUNCTIONS
# =============================================================================


class CombinedLoss(tf.keras.losses.Loss):
    """
    Combined Huber + MAE loss function for robust training.

    This loss function blends Huber loss (robust to outliers) with MAE (interpretable
    scale) to balance training stability and prediction accuracy for financial time
    series data, which often contains extreme values.

    The weighted combination (70% Huber, 30% MAE) provides gradient stability during
    early training while maintaining sensitivity to prediction errors in later epochs.

    Args:
        name: Optional name for the loss function (default: "combined_loss")
    """

    def __init__(self, name="combined_loss"):
        super().__init__(name=name)
        self.huber = Huber(delta=1.0)
        self.mae = MeanAbsoluteError()

    def call(self, y_true, y_pred):
        # Compute Huber and MAE components separately before combining
        huber_loss = self.huber(y_true, y_pred)
        mae_loss = self.mae(y_true, y_pred)
        # Weighted combination prioritizes Huber for gradient stability
        return 0.7 * huber_loss + 0.3 * mae_loss


# =============================================================================
# MAIN TRAINER CLASS: TPALSTMTRAINER
# =============================================================================


class TPALSTMTrainer:
    """
    Baseline Temporal Pattern Attention (TPA) LSTM trainer for ETF price prediction.

    This class encapsulates the complete training workflow for the TPA-LSTM model,
    including model construction, training with advanced callbacks, comprehensive
    evaluation with scaled/unscaled metrics, and prediction functionality.

    Key capabilities:
    - 7-day multi-output prediction horizon for ETF price forecasting
    - Variable-level attention mechanism to weight feature importance dynamically
    - Advanced training techniques: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
    - Dual evaluation metrics (scaled for training stability, unscaled for interpretation)
    - Integrated logging and model serialization

    Note: Configuration is passed via dictionary following the project's config schema.
    Ensure all required keys ('base_dataset', 'baseline_tpa_lstm', 'storage') are present.
    """

    def __init__(self, config: Dict, enhanced_mode: str = None) -> None:
        """
        Initialize TPA-LSTM trainer with configuration.

        Args:
            config: Training configuration dictionary containing:
                - base_dataset: timestep, input_size, output_size, batch_size
                - baseline_tpa_lstm: model hyperparameters and training settings
                - storage: paths for logs, models, and scalers

        Note: Logger and model are initialized during construction. Ensure config
        paths are writable before instantiation.
        """
        self.config = config

        current_file: Path = Path(__file__).resolve()
        self.main_dir_path: Path = current_file.parent.parent.parent

        # Configure logging with file handler for training persistence
        logs_dir = self.main_dir_path / self.config["storage"]["logs_dir"]
        self.logger = setup_logger(__name__, logs_dir / "tpa_lstm.log")

        # Directory for storing/retrieving feature scalers during evaluation
        self.scaler_dir = self.main_dir_path / self.config["storage"]["scaler_dir"]

        self.enhanced_mode = enhanced_mode

        # Build model architecture immediately upon initialization
        self.model = self._build_model()

        if not enhanced_mode:
            self.logger.info("Baseline TPA-LSTM Mode")
        elif enhanced_mode == "page_rank":
            self.logger.info("Enhanced Page Rank TPA-LSTM Mode")
        elif enhanced_mode == "hybrid":
            self.logger.info("Enhanced Hybrid TPA-LSTM Mode")

    def _build_model(self):
        """
        Construct the Baseline TPA-LSTM model architecture.

        The architecture follows four stages:
        1. LSTM Encoder: Extracts temporal features from input sequences
        2. Per-Variable Pattern Extraction: Applies parallel Conv1D filters to
           capture variable-specific temporal patterns at multiple scales
        3. Variable-Level Attention: Computes attention weights to dynamically
           weight feature importance based on context
        4. Prediction Head: Combines LSTM final state with attention context
           vector for multi-step output prediction

        Returns:
            Compiled Keras Model ready for training with AdamW optimizer and
            CombinedLoss objective.

        Note: The attention mechanism uses additive (Bahdanau-style) attention
        with learnable projections for both variable features and LSTM hidden state.
        """
        if not self.enhanced_mode:
            input_size = self.config["dataset"]["input_size"]
        elif self.enhanced_mode == "page_rank" or self.enhanced_mode == "hybrid":
            input_size = self.config["dataset"]["enhanced_input_size"]

        timestep = self.config["dataset"]["timestep"]
        output_size = self.config["dataset"]["output_size"]

        hidden_unit = self.config["tpa_lstm"]["hidden_unit"]
        conv_channels = self.config["tpa_lstm"]["conv_channels"]
        kernel_sizes = self.config["tpa_lstm"]["kernel_sizes"]
        attn_dim = self.config["tpa_lstm"]["attn_dim"]
        dropout = self.config["tpa_lstm"]["dropout"]

        # =============================================================================
        # STAGE 1: LSTM ENCODER - EXTRACT TEMPORAL FEATURES FROM INPUT SEQUENCES
        # =============================================================================
        # Input shape: (batch, timesteps, features)
        inputs = layers.Input(shape=(timestep, input_size))

        # First LSTM layer returns sequences for TPA attention mechanism
        lstm_out = layers.LSTM(hidden_unit, return_sequences=True, return_state=False)(inputs)
        # Second LSTM layer extracts final hidden state for prediction head
        # Note: Using separate LSTM call ensures clean separation of sequence vs. final state
        lstm_last_hidden = layers.LSTM(hidden_unit, return_sequences=False)(inputs)

        # =============================================================================
        # STAGE 2: PER-VARIABLE PATTERN EXTRACTION WITH MULTI-SCALE CONVOLUTIONS
        # =============================================================================
        # Project LSTM outputs to expanded dimension for variable/channel separation
        # Shape transformation: (B, T, hidden) -> (B, T, N*C) where N=input_size, C=conv_channels
        proj = layers.Dense(input_size * conv_channels)(lstm_out)  # (B, T, N*C)

        # Reshape to separate variables and convolution channels for independent processing
        # Lambda layer handles dynamic batch size during training/inference
        def reshape_func(x):  # -> Any:
            batch_size = tf.shape(x)[0]
            return tf.reshape(x, [batch_size, timestep, input_size, conv_channels])

        proj = layers.Lambda(reshape_func)(proj)  # (B, T, N, C)

        # Process each input variable independently through parallel convolutional filters
        # This enables the model to learn variable-specific temporal patterns at multiple scales
        processed_vars = []
        for i in range(input_size):
            # Slice variable i features for independent processing
            var_slice = layers.Lambda(lambda x: x[:, :, i, :])(proj)  # (B, T, conv_channels)

            # Apply 3 parallel Conv1D layers with different kernel sizes to capture
            # short, medium, and long-term temporal patterns for this variable
            conv_outputs = []
            for kernel_size in kernel_sizes:
                conv_out = layers.Conv1D(
                    filters=conv_channels,
                    kernel_size=kernel_size,
                    padding="same",
                    activation="relu",
                )(
                    var_slice
                )  # (B, T, conv_channels)
                conv_outputs.append(conv_out)

            # Element-wise summation fuses multi-scale pattern representations
            summed_conv = layers.Add()(conv_outputs)  # (B, T, conv_channels)

            # Global average pooling aggregates temporal information into fixed-length feature vector
            pooled = layers.GlobalAveragePooling1D()(summed_conv)  # (B, conv_channels)
            processed_vars.append(pooled)

        # Stack variable features into unified tensor for attention computation
        # Expand dimensions then concatenate along variable axis: (B, N, conv_channels)
        expanded_vars = []
        for i in range(input_size):
            expanded_var = layers.Lambda(lambda x: tf.expand_dims(x, axis=1))(
                processed_vars[i]
            )  # (B, 1, conv_channels)
            expanded_vars.append(expanded_var)

        # Concatenate all variable features: C = [c_1, c_2, ..., c_N]
        C = layers.Concatenate(axis=1)(expanded_vars)  # (B, N, conv_channels)

        # =============================================================================
        # STAGE 3: VARIABLE-LEVEL ADDITIVE ATTENTION MECHANISM
        # =============================================================================
        # Project variable features to attention dimension for compatibility with LSTM state
        Wc_C = layers.Dense(attn_dim)(C)  # (B, N, attn_dim)

        # Project final LSTM hidden state to same attention dimension
        # Additive attention computes alignment scores via tanh(W_h*h_T + W_c*c_i)
        Wh_ht = layers.Dense(attn_dim)(lstm_last_hidden)  # (B, attn_dim)
        # Repeat vector enables broadcasting addition across all N variables
        expanded_Wh_ht = layers.RepeatVector(input_size)(Wh_ht)  # (B, N, attn_dim)
        # Compute attention logits with tanh nonlinearity
        tanh_input = layers.Lambda(lambda x: tf.nn.tanh(x[0] + x[1]))(
            [expanded_Wh_ht, Wc_C]
        )  # (B, N, attn_dim)

        # Learnable projection to scalar attention scores (v^T transformation)
        attention_scores = layers.Dense(1, activation=None, use_bias=False)(tanh_input)  # (B, N, 1)
        attention_scores_squeezed = layers.Lambda(lambda x: tf.squeeze(x, axis=-1))(
            attention_scores
        )  # (B, N)

        # Softmax normalization yields attention weights that sum to 1 across variables
        alpha = layers.Softmax(axis=1)(attention_scores_squeezed)  # (B, N)

        # Compute context vector as weighted sum of variable features
        # This dynamically emphasizes the most relevant input variables for prediction
        alpha_expanded = layers.Lambda(lambda x: tf.expand_dims(x, axis=-1))(alpha)  # (B, N, 1)
        context_vector = layers.Lambda(lambda x: tf.reduce_sum(x[0] * x[1], axis=1))(
            [alpha_expanded, C]
        )  # (B, conv_channels)

        # =============================================================================
        # STAGE 4: PREDICTION HEAD - COMBINE CONTEXT WITH LSTM STATE
        # =============================================================================
        # Concatenate final LSTM state with attention context for comprehensive representation
        concatenated = layers.Concatenate(axis=1)(
            [lstm_last_hidden, context_vector]
        )  # (B, hidden_unit + conv_channels)

        # Dense layer with ReLU activation learns nonlinear prediction mapping
        dense_out = layers.Dense(128, activation="relu")(concatenated)
        # Dropout regularization prevents overfitting to training data patterns
        dropout_out = layers.Dropout(dropout)(dense_out)

        # Final linear projection to output dimension (multi-step prediction horizon)
        output = layers.Dense(output_size)(dropout_out)  # (B, H)
        # Note: Output shape is (batch, output_size) for direct multi-step forecasting

        # Create and compile Keras model
        model = tf.keras.Model(inputs=inputs, outputs=output)

        # Configure AdamW optimizer with weight decay for stable convergence
        initial_lr = self.config["tpa_lstm"]["initial_lr"]
        weight_decay = self.config["tpa_lstm"]["weight_decay"]

        # AdamW optimizer decouples weight decay from gradient updates for better generalization
        optimizer = AdamW(learning_rate=initial_lr, weight_decay=weight_decay)

        model.compile(
            optimizer=optimizer,
            loss=CombinedLoss(),  # Robust loss function for financial time series
            metrics=["mae", "mse"],  # Track interpretable error metrics during training
        )

        self.logger.info("ETF TPA-LSTM model built successfully")
        return model

    def train(self, train_data, val_data) -> Dict:
        """
        Train the TPA-LSTM model with advanced regularization techniques.

        Implements a robust training loop with:
        - Early stopping to prevent overfitting based on validation loss
        - Learning rate reduction on plateau for fine-grained convergence
        - Model checkpointing to preserve best-performing weights
        - Batched tf.data.Dataset pipeline for efficient memory usage

        Args:
            train_data: Training data as tf.data.Dataset object
            val_data: Validation data as tf.data.Dataset object

        Returns:
            Dictionary containing:
                - history: Keras History object with training metrics per epoch
                - epochs_trained: Actual number of epochs completed (may be < max due to early stopping)

        Note: Model weights are automatically saved to configured storage directory
        with timestamped filenames for experiment tracking.
        """
        early_stopping_patience = self.config["tpa_lstm"]["early_stopping_patience"]
        reduce_lr_factor = self.config["tpa_lstm"]["reduce_lr_factor"]
        reduce_lr_patience = self.config["tpa_lstm"]["reduce_lr_patience"]

        # Configure training callbacks for automated regularization and model management
        callbacks_list = [
            # Halt training when validation loss stops improving to prevent overfitting
            callbacks.EarlyStopping(
                monitor="val_loss",
                patience=early_stopping_patience,  # 15 epochs patience as requested
                restore_best_weights=True,  # Revert to best validation epoch weights
            ),
            # Reduce learning rate when plateau detected to escape local minima
            callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=reduce_lr_factor, patience=reduce_lr_patience
            ),
        ]

        # Setup model checkpoint directory with timestamp for experiment tracking
        if not self.enhanced_mode:
            models_dir = self.main_dir_path / self.config["storage"]["models_dir"]["base_tpa_lstm"]
        elif self.enhanced_mode == "page_rank":
            models_dir = self.main_dir_path / self.config["storage"]["models_dir"]["e_pr_tpa_lstm"]
        elif self.enhanced_mode == "hybrid":
            models_dir = self.main_dir_path / self.config["storage"]["models_dir"]["e_hyb_tpa_lstm"]

        models_dir.mkdir(parents=True, exist_ok=True)

        curr_time = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")

        # Save best model by validation loss for later inference and analysis
        checkpoint = callbacks.ModelCheckpoint(
            filepath=os.path.join(models_dir, f"{curr_time}.h5"),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            save_weights_only=False,  # Save full model architecture + weights for portability
        )
        callbacks_list.append(checkpoint)

        epochs = self.config["tpa_lstm"]["epochs"]
        batch_size = self.config["dataset"]["batch_size"]

        self.logger.info(f"Starting training TPA-LSTM for {epochs} epochs")

        # Apply batching to datasets for efficient gradient computation
        train_dataset = train_data.batch(batch_size)
        val_dataset = val_data.batch(batch_size)

        # Train model with progress monitoring and callback-driven regularization
        history = self.model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=epochs,
            callbacks=callbacks_list,
            verbose=1,  # Progress bar output for training monitoring
        )

        self.logger.info("TPA-LSTM training completed")

        return {"history": history.history, "epochs_trained": len(history.history["loss"])}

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

        warnings.filterwarnings("ignore", category=RuntimeWarning)  # Suppress log(0) warnings

        test_batch_size = self.config["dataset"]["test_batch_size"]
        self.logger.info("Evaluating LSTM model on log return forecasts")

        # =============================================================================
        # 1. PREPARE DATA: REMOVE SCALER IDENTIFIER, GET PREDICTIONS
        # =============================================================================
        clean_test_output = test_output.drop(
            test_output.columns[-1], axis=1
        ).to_numpy()  # Log returns
        test_dataset = tf.data.Dataset.from_tensor_slices((test_input, clean_test_output)).batch(
            test_batch_size
        )

        # Get predictions ONCE (scaled log returns)
        y_pred_scaled = self.model.predict(test_dataset, verbose=0)
        y_true_scaled = clean_test_output

        # Inverse transform to log return space (NOT prices)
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

            # Inverse transform: scaled → log returns
            true_ret = scaler.inverse_transform(y_true_scaled[idx : idx + 1]).flatten()
            pred_ret = scaler.inverse_transform(y_pred_scaled[idx : idx + 1]).flatten()

            y_true_return.append(true_ret)
            y_pred_return.append(pred_ret)

        y_true_return = np.array(y_true_return)  # Shape: (n_samples, 7)
        y_pred_return = np.array(y_pred_return)
        n_samples, horizon = y_true_return.shape  # horizon = 7

        if not self.enhanced_mode:
            np.save(self.main_dir_path / "models/base_tpa_lstm/pred.npy", y_pred_return)
        else:
            y_base_pred_return = np.load(self.main_dir_path / "models/base_tpa_lstm/pred.npy")

        # =============================================================================
        # 2. CORE ACCURACY METRICS (LOG RETURN SPACE)
        # =============================================================================
        # MAE: Average absolute return error (Gu et al., 2020)
        mae_return = np.mean(np.abs(y_true_return - y_pred_return))

        # RMSE: Penalizes large return errors (Hyndman & Athanasopoulos, 2018)
        rmse_return = np.sqrt(np.mean((y_true_return - y_pred_return) ** 2))

        # Directional Accuracy: % correct sign predictions (Leung et al., 2000)
        directional_accuracy = np.mean(np.sign(y_true_return) == np.sign(y_pred_return))

        # Custom loss value (aligned with training objective)
        huber = tf.keras.losses.Huber(delta=1.0)
        mae_loss_fn = tf.keras.losses.MeanAbsoluteError()
        huber_val = huber(y_true_scaled, y_pred_scaled).numpy()
        mae_val = mae_loss_fn(y_true_scaled, y_pred_scaled).numpy()
        custom_loss = 0.7 * huber_val + 0.3 * mae_val

        # Information Coefficient: Spearman rank correlation (Grinold & Kahn, 1999)
        # Measures monotonic relationship; robust to outliers
        ic_values = []
        for t in range(horizon):
            rho, _ = spearmanr(y_true_return[:, t], y_pred_return[:, t])
            ic_values.append(rho if not np.isnan(rho) else 0.0)
        information_coefficient = np.mean(ic_values)

        # =============================================================================
        # 4. STATISTICAL RIGOR METRICS
        # =============================================================================
        # Diebold-Mariano Test: Is forecast accuracy difference significant?
        # Compares squared errors against naive baseline (zero forecast)
        if not self.enhanced_mode:
            dm_pval = None
        else:
            dm_pval = self._diebold_mariano_test(
                y_true_return, y_base_pred_return, y_pred_return, horizon=horizon
            )

        # Calibration Slope: Regression of actual on predicted returns
        # Slope ≈ 1: well-calibrated; <1: overconfident; >1: underconfident
        # (Gneiting & Katzfuss, 2014)
        y_true_flat = y_true_return.flatten()
        y_pred_flat = y_pred_return.flatten()
        mask = ~np.isnan(y_true_flat) & ~np.isnan(y_pred_flat)

        if np.sum(mask) > 2:
            slope, intercept, _, _, _ = stats.linregress(y_pred_flat[mask], y_true_flat[mask])
            calibration_slope = slope
        else:
            calibration_slope = np.nan
        # =============================================================================
        # 6. MULTI-STEP HORIZON ANALYSIS
        # =============================================================================
        # Per-day MAE: Diagnose accuracy decay across 7-day horizon
        per_day_mae = [
            np.mean(np.abs(y_true_return[:, t] - y_pred_return[:, t])) for t in range(horizon)
        ]

        # Decay ratio: How much does error grow from day 1 to day 7?
        decay_ratio = per_day_mae[-1] / per_day_mae[0] if per_day_mae[0] > 1e-8 else np.inf

        # Horizon-weighted MAE: Weight near-term predictions more heavily
        # (common in trading: day 1 prediction more valuable than day 7)
        weights = np.array([7, 6, 5, 4, 3, 2, 1])  # Linear decay weights
        weights = weights / np.sum(weights)  # Normalize
        weighted_mae = np.sum([per_day_mae[t] * weights[t] for t in range(horizon)])

        # =============================================================================
        # 9. RETURN COMPREHENSIVE METRICS DICTIONARY
        # =============================================================================
        return {
            # Training-aligned metric
            "custom_loss": float(custom_loss),
            # Core accuracy (log return space) ⭐ PRIMARY
            "mae_return": float(mae_return),
            "rmse_return": float(rmse_return),
            "directional_accuracy": float(directional_accuracy),
            # Relative performance
            "information_coefficient": float(information_coefficient),
            # Statistical rigor
            "diebold_mariano_pval": dm_pval if dm_pval is not None else None,
            "calibration_slope": (
                float(calibration_slope) if not np.isnan(calibration_slope) else None
            ),
            # Multi-step analysis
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
        # Flatten across samples & horizon for pooled test
        y_true_flat = y_true.flatten()
        y_base_flat = y_pred_baseline.flatten()
        y_enh_flat = y_pred_enhanced.flatten()

        # Remove NaN/inf
        mask = np.isfinite(y_true_flat) & np.isfinite(y_base_flat) & np.isfinite(y_enh_flat)
        y_true_c = y_true_flat[mask]
        y_base_c = y_base_flat[mask]
        y_enh_c = y_enh_flat[mask]

        if len(y_true_c) < 10:
            return {"dm_statistic": np.nan, "p_value": np.nan, "better_model": "insufficient_data"}

        # =============================================================================
        # LOSS DIFFERENTIAL: D = LOSS_BASELINE - LOSS_ENHANCED
        # =============================================================================
        loss_baseline = (y_true_c - y_base_c) ** 2
        loss_enhanced = (y_true_c - y_enh_c) ** 2
        d = loss_baseline - loss_enhanced  # d > 0 → Enhanced wins; d < 0 → Baseline wins

        d_bar = np.mean(d)
        T = len(d)

        if np.abs(d_bar) < 1e-10:
            return {"dm_statistic": 0.0, "p_value": 1.0, "better_model": "tie"}

        # =============================================================================
        # HAC VARIANCE ESTIMATION (NEWEY-WEST / BARTLETT WEIGHTS)
        # =============================================================================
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
        # DM STATISTIC & P-VALUE
        # =============================================================================
        dm_stat = d_bar / np.sqrt(lr_var / T)
        p_value = 2 * (1 - stats.norm.cdf(np.abs(dm_stat)))

        # Determine winner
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
                where timesteps matches model's configured sequence length and
                features matches the number of input variables.

        Returns:
            Predictions with shape (batch_size, output_size) representing
            multi-step forecasts for each input sequence.

        Note: Input data should be preprocessed using the same scaling pipeline
        as training data for consistent predictions.
        """
        return self.model.predict(X)

    def get_model_summary(self):
        """
        Print detailed model architecture summary to console.

        Displays layer names, output shapes, and parameter counts for
        debugging architecture configuration and verifying model structure.

        Note: Output follows Keras model.summary() format with total parameter
        count and breakdown of trainable vs. non-trainable parameters.
        """
        self.model.summary()