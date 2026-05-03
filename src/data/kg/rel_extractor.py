# =============================================================================
# Financial Relationship Extraction Module
# =============================================================================
"""
Module for extracting financial relationships from text using entity pairs.

This module provides the RelExtractor class, which handles the complete pipeline
for relationship extraction including data preprocessing, model inference, and
result persistence with schema validation.

Key Features:
    - Batch processing for efficient large-scale extraction
    - Schema-based validation of entity type pairs and relationships
    - Confidence thresholding to filter low-quality predictions
    - Structured logging for monitoring and debugging
"""

# =============================================================================
# Imports & Configuration
# =============================================================================
import sys
import json
from logging import Logger
from typing import List, Dict, Tuple, Any
from itertools import permutations
from pathlib import Path

# Local Modules
# Add project root to sys.path to enable absolute imports from project base
_project_root: Path = Path(__file__).resolve().parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.append(str(_project_root))

from data.kg.re_model import FinREModel
from data.kg.rel_schema import RelSchema
from data.kg.models import RelEnhancedInput, RelOutput
from utils.setup_utils import load_config, setup_logger


# =============================================================================
# Relationship Extractor Class
# =============================================================================
class RelExtractor:
    """
    Main class for financial relationship extraction pipeline.

    This class orchestrates the end-to-end process of extracting relationships
    between financial entities from text, including model loading, input
    preprocessing, batch inference, and result validation/persistence.

    Attributes:
        config: Configuration dictionary loaded from JSON file
        batch_size: Number of samples per training batch
        to_process: Maximum number of rows to process (-1 for unlimited)
        to_parse_batch: Number of inputs to accumulate before batch prediction
        logger: Logger instance for this module
        model: FinREModel instance for relationship prediction
        schema: RelSchema instance for relationship validation

    Example:
        >>> extractor = RelExtractor(config_path="./config/re_config.json")
        >>> extractor.train_bert()  # Train the underlying model
        >>> # Results are automatically written to configured output paths
    """

    def __init__(
        self,
        config_path: str,
    ):
        """
        Initialize the extractor with configuration and dependencies.

        Args:
            config_path: Path to JSON configuration file containing model
                parameters, storage paths, and processing settings

        Note:
            Model and schema instances are instantiated internally based on
            configuration. Ensure config file contains valid 're_param' and
            'storage' sections.
        """
        # Load configuration from file
        self.config: dict = load_config(config_path)

        self.inference: bool = self.config["re_param"]["inference"]

        # Extract processing parameters from configuration
        self.batch_size: int = self.config["re_param"]["batch_size"]
        self.to_process: int = self.config["re_param"]["to_process"]
        self.to_parse_batch: int = self.config["re_param"]["to_parse_batch"]
        self.curr_batch: int = self.config["re_param"]["curr_batch"]

        # Setup logging with file handler for persistent logs
        current_file: Path = Path(__file__).resolve()
        main_dir_path: Path = current_file.parent.parent.parent.parent

        if not self.inference:
            self.ner_data_path: Path = main_dir_path / self.config["storage"]["ner_data_path"]
            self.re_data_path: Path = main_dir_path / self.config["storage"]["re_data_path"]
            self.ent_rel_tri_data_path: Path = (
                main_dir_path / self.config["storage"]["ent_rel_tri_data_path"]
            )

        elif self.inference:
            self.ner_data_path: Path = main_dir_path / self.config["storage"]["ner_infer_data_path"]
            self.re_data_path: Path = main_dir_path / self.config["storage"]["re_infer_data_path"]
            self.ent_rel_tri_data_path: Path = (
                main_dir_path / self.config["storage"]["ent_rel_tri_infer_data_path"]
            )

        logs_dir: Path = main_dir_path / self.config["storage"]["logs_dir"] / "rel_extractor.log"
        self.logger: Logger = setup_logger(__name__, logs_dir)

        # Initialize model and schema components
        self.model: FinREModel = FinREModel(config_path)
        self.schema: RelSchema = RelSchema()

        self.logger.info("RelExtractor initialized with config: %s", config_path)

    def train_bert(self) -> None:
        """
        Train the underlying BERT-based relationship extraction model.

        Delegates training to the FinREModel instance. Training data paths
        and hyperparameters are loaded from the configuration file.

        Note:
            Ensure training data is preprocessed and available at the paths
            specified in the configuration before calling this method.
        """
        self.model.train()

    def extract_relationships(self) -> None:
        """
        Extract relationships from NER-annotated text data in batch mode.

        Reads input data from the configured NER data path, generates entity
        pair inputs, performs batch prediction, validates results against the
        schema, and writes qualified relationships to output files.

        Processing Flow:
            1. Load model weights for inference
            2. Stream NER-annotated data line-by-line for memory efficiency
            3. Generate all valid entity pairs using permutations
            4. Accumulate inputs until batch size threshold is reached
            5. Run batch prediction and filter by confidence/schema validation
            6. Write results to relationship and triplet output files
            7. Log progress at batch completion intervals

        Note:
            - Results are written incrementally to avoid memory accumulation
            - Entity pairs with confidence < 0.05 or invalid schema mappings
              are filtered before persistence
            - Processing stops after `to_process` rows if value is non-negative
        """
        self.model.load_model()
        processed_rows = 0
        parsed_rows = 0
        inputs: List[RelEnhancedInput] = []

        with open(self.ner_data_path, "r", encoding="utf-8") as f_in:
            for line in f_in:
                if not line.strip():
                    continue

                data: Dict[str, Any] = json.loads(line)
                date: str = None

                if not self.inference:
                    inputs.extend(self._parser_wrapper(data))

                elif self.inference:
                    date = data.get("date", None)

                    for entry in data.get("records", []):
                        inputs.extend(self._parser_wrapper(entry))

                parsed_rows += 1
                processed_rows += 1

                # Trigger batch prediction when accumulation threshold is reached
                if self.inference or parsed_rows >= self.to_parse_batch:
                    result: List[RelOutput] = self.model.predict_batch(inputs)

                    # Write validated predictions to output files in append mode
                    with open(self.re_data_path, "a", encoding="utf-8") as f, open(
                        self.ent_rel_tri_data_path, "a", encoding="utf-8"
                    ) as f_tri:
                        f_list = []
                        f_tri_list = []

                        for re in result:
                            conf: float = re.confidence
                            i1, i2 = re.ent_1_id, re.ent_2_id
                            pair: Tuple[str, str] = re.ent_type_pair
                            rel: str = re.label

                            # Filter low-confidence predictions to reduce noise
                            if conf < 0.05:
                                continue

                            # Exclude self-referential relationships (entity paired with itself)
                            if i1 == i2:
                                continue

                            # Validate entity type pair and relationship against schema
                            if self.schema.val_rel(pair, rel):
                                if not self.inference:
                                    f.write(json.dumps(self.rel_to_dict(re)) + "\n")
                                    f_tri.write(json.dumps([i1, i2, rel]) + "\n")

                                elif self.inference:
                                    f_list.append(self.rel_to_dict(re))
                                    f_tri_list.append([i1, i2, rel])

                        if f_list and f_tri_list:
                            f.write(json.dumps({"date": date, "rel": f_list}) + "\n")
                            f_tri.write(json.dumps({"date": date, "rel": f_tri_list}) + "\n")

                    # Reset batch accumulators after flush

                    self.curr_batch += 1
                    if not self.inference:
                        self.logger.info(
                            msg=f"Batch of {self.to_parse_batch} complete. Batch {self.curr_batch}"
                        )

                    elif self.inference:
                        batch: int = len(data.get("records", []))
                        self.logger.info(msg=f"Batch of {batch} complete. Batch {self.curr_batch}")
                    parsed_rows = 0
                    inputs = []

                # Respect processing limit if configured (negative value = unlimited)
                if self.to_process >= 0 and processed_rows > self.to_process:
                    self.logger.info("Reached processing limit of %d rows", self.to_process)
                    break

            if inputs:
                result: List[RelOutput] = self.model.predict_batch(inputs)

                # Write validated predictions to output files in append mode
                with open(self.re_data_path, "a", encoding="utf-8") as f, open(
                    self.ent_rel_tri_data_path, "a", encoding="utf-8"
                ) as f_tri:
                    for re in result:
                        conf: float = re.confidence
                        i1, i2 = re.ent_1_id, re.ent_2_id
                        pair: Tuple[str, str] = re.ent_type_pair
                        rel: str = re.label

                        # Filter low-confidence predictions to reduce noise
                        if conf < 0.05:
                            continue
                        # Exclude self-referential relationships (entity paired with itself)
                        if i1 == i2:
                            continue
                        # Validate entity type pair and relationship against schema
                        if self.schema.val_rel(pair, rel):
                            f.write(json.dumps(self.rel_to_dict(re)) + "\n")
                            f_tri.write(json.dumps([i1, i2, rel]) + "\n")

                    self.curr_batch += 1
                    self.logger.info(
                        msg=f"Batch of {parsed_rows} complete. Batch {self.curr_batch}"
                    )

    def _parser_wrapper(self, data: Dict[str, Any]) -> List[RelEnhancedInput] | list:
        """
        Parse input data and generate relationship extraction inputs.

        Validates that input records contain required text and sufficient
        entities before delegating to _generate_input for entity pair
        processing.

        Args:
            data: Dictionary containing 'text' and 'entities' fields from
                NER-annotated input

        Returns:
            List of RelEnhancedInput objects for valid entity pairs, or
            empty list if input fails validation

        Note:
            Records with missing text or fewer than 2 entities are logged
            as warnings and skipped to prevent downstream errors.
        """
        text: str = data.get("text", "")
        entities: List[dict] = data.get("entities", [])

        # Skip records missing required text content
        if not text:
            self.logger.warning("No text found for row; skipping")
            return []

        # Require at least 2 entities to form a relationship pair
        if not entities or len(entities) < 2:
            self.logger.warning("Insufficient entities (<2) for relationship extraction; skipping")
            return []

        return self._generate_input(text, entities)

    def _generate_input(self, text: str, entities: List[dict]) -> List[RelEnhancedInput]:
        """
        Generate model inputs for all valid entity pairs in text.

        Creates RelEnhancedInput instances for each ordered pair of entities
        whose type combination is permitted by the relationship schema. Each
        input includes entity-marked text with special tokens for model attention.

        Args:
            text: Raw input text containing entity mentions
            entities: List of entity dictionaries with 'type', 'name', 'id',
                'start', and 'end' fields

        Returns:
            List of RelEnhancedInput objects ready for model prediction

        Note:
            Uses permutations to generate ordered pairs (A,B) and (B,A) as
            relationship directionality may matter for certain relation types.
        """
        curr_input: List[RelEnhancedInput] = []

        for e1, e2 in permutations(entities, 2):
            type_pair = (e1["type"], e2["type"])

            # Only generate inputs for entity type pairs allowed by schema
            if self.schema.val_pair(type_pair):
                marked_text = self.mark_entities(text, e1, e2)
                curr_input.append(
                    RelEnhancedInput(
                        marked_text=marked_text,
                        ent_type_pair=type_pair,
                        ent_1_name=e1["name"],
                        ent_1_id=e1["id"],
                        ent_2_name=e2["name"],
                        ent_2_id=e2["id"],
                    )
                )
        return curr_input

    def mark_entities(self, text: str, entity1: Dict, entity2: Dict) -> str:
        """
        Insert special marker tokens around entity spans in text.

        Wraps each entity mention with start/end tags (<E1>/<E1>, <E2>/<E2>)
        to help the model attend to entity boundaries during relationship
        classification.

        Args:
            text: Original text containing entity mentions
            entity1: First entity dictionary with 'start' and 'end' indices
            entity2: Second entity dictionary with 'start' and 'end' indices

        Returns:
            Text with entity marker tokens inserted at appropriate positions

        Note:
            Entities are sorted by start index in descending order before
            insertion to prevent character offset shifts from affecting
            subsequent insertions.
        """
        entities = [
            (entity1["start"], entity1["end"], "<E1>", "</E1>"),
            (entity2["start"], entity2["end"], "<E2>", "</E2>"),
        ]
        # Sort descending by start index to prevent offset shifting during insertion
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

    def rel_to_dict(self, obj: RelOutput) -> dict:
        """
        Convert RelOutput dataclass instance to JSON-serializable dictionary.

        Args:
            obj: RelOutput instance containing prediction results

        Returns:
            Dictionary with string keys and JSON-compatible values suitable
            for file serialization or API response

        Note:
            Tuple fields (e.g., ent_type_pair) are explicitly converted to
            lists to ensure JSON compatibility.
        """
        return {
            "ent_type_pair": list(obj.ent_type_pair),
            "ent_1_name": obj.ent_1_name,
            "ent_1_id": obj.ent_1_id,
            "ent_2_name": obj.ent_2_name,
            "ent_2_id": obj.ent_2_id,
            "label": obj.label,
            "confidence": obj.confidence,
        }
