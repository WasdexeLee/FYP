# =============================================================================
# Financial Relation Extraction Module
# =============================================================================
"""
Financial relation extraction using fine-tuned transformer models.

This module implements a unified Keras model for extracting semantic relations
between financial entities (e.g., companies, persons, instruments) from text.
It supports entity marker injection, class-imbalance handling, and batch
inference with confidence scoring.

Typical usage:
    model = FinREModel(config_path="config/re_config.json")
    model.load_model()  # or model.train()
    results = model.predict_batch(enhanced_inputs)

Note:
    Requires pre-downloaded transformer weights and schema configuration.
"""

# -----------------------------------------------------------------------------
# Imports & Configuration
# -----------------------------------------------------------------------------
import sys
import json
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
from logging import Logger
from datetime import datetime
from collections import defaultdict
from tqdm import tqdm

import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers.schedules import PolynomialDecay

from transformers import AutoTokenizer, TFAutoModel
from sklearn.utils.class_weight import compute_class_weight as sk_compute_class_weight
import numpy as np

# Local Modules
# Add project root to sys.path to enable absolute imports of local packages.
_project_root: Path = Path(__file__).resolve().parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.append(str(_project_root))

from data.kg.rel_schema import RelSchema
from data.kg.models import RelEnhancedInput, RelOutput
from utils.setup_utils import load_config, setup_logger


# =============================================================================
# Unified Financial Relation Extraction Model
# =============================================================================
class FinREModel(tf.keras.Model):
    """
    Unified model for financial relation extraction with entity marker support.

    This model fine-tunes a pretrained transformer (e.g., BERT) to classify
    relations between two marked entities in financial text. Entity positions
    are indicated via special tokens (<E1>, <E2>), and representations are
    constructed from CLS + entity start tokens + interaction features.

    Attributes:
        config (dict): Configuration dictionary loaded from JSON path.
        tokenizer: Hugging Face tokenizer with added entity marker tokens.
        bert: Base transformer model for contextual embeddings.
        classifier: Dense head for relation classification.
        schema (RelSchema): Relation schema utility for label encoding/decoding.
        logger (Logger): Configured logger for training/inference events.

    Note:
        Model expects input texts with entity markers pre-inserted via
        _mark_entities(). Raw text preprocessing is handled externally.
    """

    def __init__(self, config_path: str):
        """
        Initialize the financial relation extraction model.

        Args:
            config_path: Path to JSON configuration file containing hyperparameters
                and storage paths.
        """
        super().__init__()

        self.config: dict = load_config(config_path)

        # Extract hyperparameters for training configuration.
        self.epochs: int = self.config["re_param"]["epochs"]
        self.batch_size: int = self.config["re_param"]["batch_size"]
        self.learning_rate: float = float(self.config["re_param"]["learning_rate"])
        self.loss: str = self.config["re_param"]["loss"]
        self.monitor: str = self.config["re_param"]["monitor"]
        self.max_length: int = self.config["re_param"]["max_length"]
        self.model_best_time: str = self.config["re_param"]["model_best_time"]

        # Load BERT model and tokenizer with entity marker support.
        model_name: str = self.config["re_param"]["model_name"]
        dropout_rate: float = self.config["re_param"]["dropout_rate"]
        num_labels: int = self.config["re_param"]["num_labels"]

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # Add special tokens for entity boundary marking during relation extraction.
        special_tokens = {"additional_special_tokens": ["<E1>", "</E1>", "<E2>", "</E2>"]}
        self.tokenizer.add_special_tokens(special_tokens)

        self.bert = TFAutoModel.from_pretrained(model_name)
        # Resize embeddings to accommodate newly added entity marker tokens.
        self.bert.resize_token_embeddings(len(self.tokenizer))

        # Classification head architecture balances representational capacity with
        # regularization to prevent overfitting on limited financial relation data.
        self.classifier = tf.keras.Sequential(
            [
                tf.keras.layers.LayerNormalization(epsilon=1e-7),
                tf.keras.layers.Dense(512, activation="gelu"),
                tf.keras.layers.Dropout(dropout_rate),
                tf.keras.layers.Dense(num_labels, activation="softmax"),
            ],
            name="relation_classifier",
        )

        self.schema: RelSchema = RelSchema()

        # Setup storage directories from configuration.
        current_file: Path = Path(__file__).resolve()
        main_dir_path: Path = current_file.parent.parent.parent.parent

        self.re_bert_dir: Path = main_dir_path / self.config["storage"]["re_bert_dir"]
        self.rel_train_data_path: Path = (
            main_dir_path / self.config["storage"]["rel_train_data_path"]
        )
        logs_dir: Path = main_dir_path / self.config["storage"]["logs_dir"] / "re_model.log"

        self.logger: Logger = setup_logger(__name__, logs_dir)
        self.logger.info("FinREModel initialized successfully")

    def get_config(self) -> dict:
        """
        Return model configuration for serialization.

        Returns:
            Dictionary containing model hyperparameters and paths.
        """
        return super().get_config()

    def save_model(self) -> None:
        """
        Save tokenizer and model weights to configured directory.

        Files are timestamped to enable version tracking. Weights are saved
        in HDF5 format for compatibility with TensorFlow loading utilities.
        """
        curr_time = datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
        self.re_bert_dir.mkdir(parents=True, exist_ok=True)

        tokenizer_path = self.re_bert_dir / f"tokenizer_{curr_time}"
        weights_path = self.re_bert_dir / f"model_{curr_time}.weights.h5"

        self.tokenizer.save_pretrained(str(tokenizer_path))
        self.save_weights(str(weights_path))

        self.logger.info(f"Model saved: tokenizer at {tokenizer_path}, weights at {weights_path}")

    def load_model(self) -> None:
        """
        Load tokenizer and model weights from configured directory.

        Note:
            Model must be built (via dummy forward pass) before loading weights
            to ensure layer weight tensors are initialized with correct shapes.
        """
        if not self.model_best_time:
            self.logger.warning("No model_best_time specified, skipping model load")
            return

        tokenizer_path = self.re_bert_dir / f"tokenizer_{self.model_best_time}"
        weights_path = self.re_bert_dir / f"model_{self.model_best_time}.weights.h5"

        if not tokenizer_path.exists() or not weights_path.exists():
            self.logger.error(f"Model files not found at {tokenizer_path} or {weights_path}")
            return

        # Reload tokenizer and resize BERT embeddings to match saved vocabulary.
        self.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))
        self.bert.resize_token_embeddings(len(self.tokenizer))

        # Build model architecture before loading weights to initialize layer shapes.
        # This is required because Keras defers weight creation until first call.
        dummy_inputs = {
            "input_ids": tf.constant([[0] * self.max_length], dtype=tf.int32),
            "attention_mask": tf.constant([[1] * self.max_length], dtype=tf.int32),
        }
        _ = self(dummy_inputs, training=False)

        # Now safe to load pretrained weights into initialized layers.
        self.load_weights(str(weights_path))
        self.logger.info(f"Model loaded successfully from: {weights_path}")

    def call(
        self,
        inputs: Union[Dict[str, tf.Tensor], tf.Tensor],
        attention_mask: Optional[tf.Tensor] = None,
        token_type_ids: Optional[tf.Tensor] = None,
        training: bool = False,
    ) -> tf.Tensor:
        """
        Forward pass implementing entity-aware relation classification.

        Extracts entity representations using marker tokens rather than fixed
        positions, making the model robust to tokenization variations. Features
        are constructed from CLS token, entity start embeddings, and their
        absolute difference to capture relational semantics.

        Args:
            inputs: Input tensor or dict containing input_ids and optional masks.
            attention_mask: Binary mask indicating non-padding tokens.
            token_type_ids: Segment IDs for sentence-pair tasks (unused here).
            training: Flag to enable dropout and other training-specific behavior.

        Returns:
            Logits tensor [batch_size, num_labels] for relation classification.
        """
        # Normalize input format: dataset pipelines yield dicts, direct calls use tensors.
        if isinstance(inputs, dict):
            input_ids = inputs["input_ids"]
            attention_mask = inputs.get("attention_mask", attention_mask)
            token_type_ids = inputs.get("token_type_ids", token_type_ids)
        else:
            input_ids = inputs

        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            training=training,
        )

        # Extract entity representations using marker tokens for robustness to
        # tokenization variations and entity length differences.
        e1_id = self.tokenizer.convert_tokens_to_ids("<E1>")
        e2_id = self.tokenizer.convert_tokens_to_ids("<E2>")

        # Create binary masks to locate marker tokens in each sequence.
        e1_mask = tf.cast(tf.equal(input_ids, e1_id), tf.int32)
        e2_mask = tf.cast(tf.equal(input_ids, e2_id), tf.int32)

        # Find first occurrence index per sequence for batched processing.
        e1_idx = tf.argmax(e1_mask, axis=1, output_type=tf.int32)
        e2_idx = tf.argmax(e2_mask, axis=1, output_type=tf.int32)

        # Shift to token immediately following marker (entity start position).
        # Clamp to valid range to handle edge cases where marker is at sequence end.
        seq_len = tf.shape(input_ids)[1]
        e1_next = tf.minimum(e1_idx + 1, seq_len - 1)
        e2_next = tf.minimum(e2_idx + 1, seq_len - 1)

        # Build batch-aligned indices for efficient gathering of entity representations.
        batch_range = tf.range(tf.shape(input_ids)[0])
        e1_indices = tf.stack([batch_range, e1_next], axis=1)
        e2_indices = tf.stack([batch_range, e2_next], axis=1)

        # Extract contextualized embeddings for entity start positions.
        e1_start = tf.gather_nd(outputs.last_hidden_state, e1_indices)
        e2_start = tf.gather_nd(outputs.last_hidden_state, e2_indices)

        # Construct feature vector combining global sequence context (CLS), individual
        # entity representations, and their interaction term. The absolute difference
        # captures relational semantics that neither entity embedding alone can express.
        pooled = tf.concat(
            [
                outputs.last_hidden_state[:, 0, :],  # CLS token: global sequence representation.
                e1_start,  # Entity 1 start token embedding.
                e2_start,  # Entity 2 start token embedding.
                tf.abs(e1_start - e2_start),  # Interaction feature for relation modeling.
            ],
            axis=-1,
        )
        return self.classifier(pooled)

    def train(self) -> None:
        """
        Execute full training pipeline with class imbalance handling.

        Orchestrates data loading, model compilation, training loop with
        callbacks, and model persistence. Uses mixed precision training
        for improved throughput on supported hardware.
        """
        self.logger.info("=" * 50)
        self.logger.info("Starting training pipeline")
        self.logger.info(f"Config: epochs={self.epochs}, batch_size={self.batch_size}")

        # Create stratified datasets with computed class weights for imbalance handling.
        train_ds, val_ds, test_ds, class_weights = self.create_training_ds()

        self.logger.info(f"Dataset split ratios: Train/Val/Test ~ 80%/10%/10%")

        # Configure callbacks for early stopping and model checkpointing.
        callbacks = self.create_callbacks()
        self.logger.info(f"Callbacks created: {[type(cb).__name__ for cb in callbacks]}")

        # Enable mixed precision training for improved throughput on supported GPUs.
        policy = tf.keras.mixed_precision.Policy("mixed_float16")
        tf.keras.mixed_precision.set_global_policy(policy)

        # Compile model with optimizer, loss, and metrics.
        self.compile_model()

        # Execute training loop with validation monitoring.
        self.fit(
            train_ds,
            validation_data=val_ds,
            epochs=self.epochs,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1,
        )

        # Persist best model weights after training completion.
        self.save_model()

        self.logger.info("Training completed successfully")
        self.logger.info("=" * 50)

    def create_training_ds(
        self,
    ) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, Dict[int, float]]:
        """
        Load, preprocess, and split training data into optimized pipelines.

        Loads JSONL data, applies entity marking and tokenization, performs
        stratified 3-way split ensuring class representation, and creates
        cached/prefetched tf.data pipelines for efficient training.

        Returns:
            Tuple of (train_dataset, val_dataset, test_dataset, class_weights_dict).
        """
        self.logger.info(f"Loading training data from: {self.rel_train_data_path}")

        if not self.rel_train_data_path.exists():
            raise FileNotFoundError(f"Training data file not found: {self.rel_train_data_path}")

        input_ids, attention_masks, labels = [], [], []

        # Load and preprocess each training example with entity marker injection.
        total_samples = 0
        with open(self.rel_train_data_path, "r", encoding="utf-8") as f_in:
            for line in f_in:
                if not line.strip():
                    continue

                total_samples += 1
                data: Dict[str, any] = json.loads(line)

                text: str = data.get("text")
                rel_data: list = data.get("rel")
                e1, e2, rel = rel_data[0], rel_data[1], rel_data[2]

                # Inject entity markers into text before tokenization.
                marked_text = self._mark_entities(text, e1, e2)

                inputs = self.tokenizer(
                    marked_text,
                    padding="max_length",
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="np",
                )

                label_id = self.schema.rel2id(rel)

                input_ids.append(inputs["input_ids"][0])
                attention_masks.append(inputs["attention_mask"][0])
                labels.append(label_id)

        self.logger.info(f"Loaded {total_samples} training samples")

        # Convert lists to numpy arrays for efficient vectorized operations.
        input_ids = np.array(input_ids)
        attention_masks = np.array(attention_masks)
        labels = np.array(labels)

        self.logger.info("Converting data to numpy arrays")

        # Perform stratified split maintaining class distribution across subsets.
        X_train, attn_train, y_train, X_val, attn_val, y_val, X_test, attn_test, y_test = (
            self._stratified_split_3way(
                input_ids, attention_masks, labels, train_ratio=0.8, val_ratio=0.1, random_state=42
            )
        )

        self.logger.info(f"Data split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")

        # Create optimized tf.data pipelines with caching and prefetching.
        train_ds = self._make_ds(X_train, attn_train, y_train, shuffle=True)
        val_ds = self._make_ds(X_val, attn_val, y_val, shuffle=False)
        test_ds = self._make_ds(X_test, attn_test, y_test, shuffle=False)

        # Compute class weights to mitigate imbalance during training.
        class_weight = self._compute_class_weights(y_train)

        self.logger.info(f"Computed class weights: {len(class_weight)} classes")

        return train_ds, val_ds, test_ds, class_weight

    def _stratified_split_3way(
        self,
        input_ids: np.ndarray,
        attention_masks: np.ndarray,
        labels: np.ndarray,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        random_state: int = 42,
    ) -> Tuple:
        """
        Perform stratified 3-way split ensuring minimum class representation.

        This method guarantees that classes with >=3 samples have at least one
        instance in each split (train/val/test), preventing evaluation errors
        from missing classes. For smaller classes, proportional allocation is
        used with floor clamping to avoid empty splits.

        Args:
            input_ids: Tokenized input sequences [n_samples, max_length].
            attention_masks: Attention masks for padding tokens.
            labels: Relation class labels [n_samples].
            train_ratio: Target proportion for training split.
            val_ratio: Target proportion for validation split.
            random_state: Seed for reproducible shuffling.

        Returns:
            Tuple of (train_X, train_attn, train_y, val_X, val_attn, val_y,
            test_X, test_attn, test_y) as numpy arrays.

        Note:
            Uses vectorized numpy indexing for memory efficiency on large datasets.
        """
        rng = np.random.default_rng(random_state)
        label_to_idx = defaultdict(list)
        for i, lbl in enumerate(labels):
            label_to_idx[lbl].append(i)

        train_idx, val_idx, test_idx = [], [], []

        for lbl, idx_list in label_to_idx.items():
            rng.shuffle(idx_list)
            n = len(idx_list)

            # Initial proportional split with floor clamping.
            n_train = max(1, int(n * train_ratio))
            n_val = max(1, int(n * val_ratio)) if n >= 2 else 0
            n_test = n - n_train - n_val

            # Guarantee representation for small classes (>=3 total samples).
            # Prevents evaluation errors from missing classes in val/test sets.
            if n >= 3 and n_test == 0:
                n_test = 1
                n_train = n - n_val - n_test
            if n >= 3 and n_val == 0:
                n_val = 1
                n_train = n - n_val - n_test
            if n_train < 1:
                n_train = 1
                n_val = max(0, n - n_train - n_test)

            train_idx.extend(idx_list[:n_train])
            val_idx.extend(idx_list[n_train : n_train + n_val])
            test_idx.extend(idx_list[n_train + n_val :])

        # Vectorized indexing for memory-efficient array slicing.
        train_idx, val_idx, test_idx = np.array(train_idx), np.array(val_idx), np.array(test_idx)

        return (
            input_ids[train_idx],
            attention_masks[train_idx],
            labels[train_idx],
            input_ids[val_idx],
            attention_masks[val_idx],
            labels[val_idx],
            input_ids[test_idx],
            attention_masks[test_idx],
            labels[test_idx],
        )

    def _make_ds(
        self,
        input_ids: np.ndarray,
        attention_masks: np.ndarray,
        labels: np.ndarray,
        shuffle: bool = False,
    ) -> tf.data.Dataset:
        """
        Create optimized tf.data.Dataset pipeline for training or inference.

        Packages inputs as dict to match model.call() signature, applies
        caching for repeated epochs, shuffling for training, and prefetching
        for pipeline parallelism.

        Args:
            input_ids: Token ID arrays [n_samples, max_length].
            attention_masks: Attention mask arrays [n_samples, max_length].
            labels: Class label arrays [n_samples].
            shuffle: Whether to shuffle dataset (True for training).

        Returns:
            Configured tf.data.Dataset yielding (inputs_dict, labels) batches.
        """
        # Package inputs as dict to match model.call() signature expecting named tensors.
        inputs_dict = {
            "input_ids": input_ids,
            "attention_mask": attention_masks,
        }

        ds = tf.data.Dataset.from_tensor_slices((inputs_dict, labels))
        ds = ds.cache()  # Cache in memory after first epoch for faster subsequent iterations.

        if shuffle:
            buffer_size = len(input_ids)
            ds = ds.shuffle(buffer_size=buffer_size, seed=42, reshuffle_each_iteration=True)
            ds = ds.batch(self.batch_size, drop_remainder=True)
            self.logger.info(f"Created shuffled training dataset (buffer_size={buffer_size})")
        else:
            ds = ds.batch(self.batch_size, drop_remainder=False)
            self.logger.info("Created validation/test dataset")

        # Prefetch next batch while current batch is being processed to overlap I/O and compute.
        ds = ds.prefetch(tf.data.AUTOTUNE)
        return ds

    @staticmethod
    def _mark_entities(text: str, entity1: Dict, entity2: Dict) -> str:
        """
        Insert special entity marker tokens around entity spans in text.

        Entities are sorted by start index in reverse order before insertion
        to prevent offset shifting when multiple entities appear in the same text.

        Args:
            text: Raw input text string.
            entity1: First entity dict with [id, type, mention, start, end] format.
            entity2: Second entity dict with same format as entity1.

        Returns:
            Text string with <E1>/<E2> markers inserted around entity mentions.
        """
        entities = [
            (entity1[3], entity1[4], "<E1>", "</E1>"),
            (entity2[3], entity2[4], "<E2>", "</E2>"),
        ]
        # Sort by start index descending to insert markers from end to start,
        # preventing character offset shifts during string manipulation.
        entities.sort(key=lambda x: x[0], reverse=True)

        marked_text = text
        for start, end, open_tag, close_tag in entities:
            marked_text = (
                marked_text[:start]
                + open_tag
                + marked_text[start:end]
                + close_tag
                + marked_text[end:]
            )
        return marked_text

    def _compute_class_weights(self, training_rel: List[int]) -> Dict[int, float]:
        """
        Compute class weights to handle imbalanced training data.

        Uses sklearn's balanced mode to compute weights inversely proportional
        to class frequencies, preventing model bias toward majority classes.

        Args:
            training_rel: List of integer class labels from training set.

        Returns:
            Dictionary mapping class IDs to computed weight values.
        """
        self.logger.info("Computing class weights for imbalanced data")

        classes = np.unique(training_rel)
        weights = sk_compute_class_weight(class_weight="balanced", classes=classes, y=training_rel)

        weights_dict = dict(zip(classes, weights))
        self.logger.info(f"Class weights computed: {weights_dict}")

        return weights_dict

    def compile_model(self) -> None:
        """
        Compile model with optimizer, loss function, and evaluation metrics.

        Uses polynomial learning rate decay with warmup-free schedule and
        gradient clipping to stabilize training dynamics.
        """
        metrics = ["accuracy"]

        # Polynomial decay schedule: gradual learning rate reduction over training.
        lr_schedule = PolynomialDecay(
            initial_learning_rate=self.learning_rate,
            decay_steps=self.epochs * 600,  # Estimate steps per epoch.
            end_learning_rate=1e-7,
            power=1.0,
        )
        # Adam optimizer with gradient clipping to prevent exploding gradients.
        optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule, clipnorm=1.0)

        self.compile(
            optimizer=optimizer,
            loss=self.loss,
            metrics=metrics,
        )

        self.logger.info(
            f"Model compiled: optimizer=Adam(lr={self.learning_rate}), "
            f"loss={self.loss}, metrics={metrics}"
        )

    def create_callbacks(self) -> List[tf.keras.callbacks.Callback]:
        """
        Create training callbacks for checkpointing and early stopping.

        Returns:
            List of configured Keras callback instances.
        """
        callbacks = [
            EarlyStopping(monitor=self.monitor, patience=15, restore_best_weights=True, verbose=1),
        ]

        return callbacks

    # -----------------------------------------------------------------------------
    # Inference Pipeline
    # -----------------------------------------------------------------------------
    def predict_batch(self, enhanced_input: List[RelEnhancedInput]) -> List[RelOutput]:
        """
        Run batched inference on preprocessed entity pairs.

        Processes input texts through tokenizer and model, applies softmax
        to obtain probabilities, and filters predictions through schema
        validation before returning structured results.

        Args:
            enhanced_input: List of RelEnhancedInput objects containing marked
                texts and entity metadata.

        Returns:
            List of RelOutput objects with predicted relations and confidence scores.

        Note:
            Progress bar respects logger level to avoid console noise during
            automated runs. Schema validation filters implausible entity-type pairs.
        """
        self.logger.info(
            f"Starting prediction: {len(enhanced_input)} texts, batch_size={self.batch_size}"
        )

        if not enhanced_input:
            self.logger.warning("Empty text list provided for prediction")
            return []

        results = []
        num_batches = (len(enhanced_input) + self.batch_size - 1) // self.batch_size

        self.logger.info(f"Number of batches: {num_batches}")

        # Wrap batch loop with tqdm for progress visualization during inference.
        # Disable progress bar when logger is below INFO level to reduce console noise.
        for i in tqdm(
            range(0, len(enhanced_input), self.batch_size),
            total=num_batches,
            desc="RE Inference",
            unit="batch",
            leave=False,  # Clean console output after completion.
            disable=not self.logger.isEnabledFor(logging.INFO),  # Respect log level.
        ):
            batch_input: List[RelEnhancedInput] = enhanced_input[i : i + self.batch_size]
            texts: List[str] = []
            pairs: List[Tuple[str, str]] = []
            e1_n: List[str] = []
            e1_i: List[str] = []
            e2_n: List[str] = []
            e2_i: List[str] = []

            # Extract fields from enhanced input objects for batch processing.
            for input_row in batch_input:
                texts.append(input_row.marked_text)
                pairs.append(input_row.ent_type_pair)
                e1_n.append(input_row.ent_1_name)
                e1_i.append(input_row.ent_1_id)
                e2_n.append(input_row.ent_2_name)
                e2_i.append(input_row.ent_2_id)

            # Tokenize batch with dynamic padding for efficient GPU utilization.
            inputs = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="tf",
            )

            # Forward pass through model to obtain relation logits.
            logits = self(inputs=inputs["input_ids"], attention_mask=inputs["attention_mask"])

            # Convert logits to probabilities and extract top predictions.
            probabilities = tf.nn.softmax(logits, axis=-1)
            predicted_ids = tf.argmax(probabilities, axis=1).numpy()
            confidence_scores = tf.reduce_max(probabilities, axis=1).numpy()

            # Post-process predictions: validate against schema constraints and
            # package results into structured output objects.
            for pred_id, conf, pair, n1, i1, n2, i2 in zip(
                predicted_ids, confidence_scores, pairs, e1_n, e1_i, e2_n, e2_i
            ):
                label = self.schema.id2rel(int(pred_id))
                # Filter predictions through schema to ensure type-compatible relations.
                if self.schema.val_rel(pair, label):
                    results.append(
                        RelOutput(
                            ent_type_pair=pair,
                            ent_1_name=n1,
                            ent_1_id=i1,
                            ent_2_name=n2,
                            ent_2_id=i2,
                            label=label,
                            confidence=float(conf),
                        )
                    )

        self.logger.info(f"Prediction complete: {len(results)} predictions generated")

        return results