#!/usr/bin/env python3
"""
Production-Ready NER and Entity Normalization Pipeline with Knowledge Base Extraction.

This module orchestrates entity extraction from financial text using spaCy NER,
followed by knowledge base linking for entity normalization. The pipeline supports
batch processing, configurable filtering, and JSONL output for downstream KG construction.

Key capabilities:
- Extracts financial entities from Wikidata to build a local knowledge base
- Performs named entity recognition using pre-trained spaCy models
- Links detected entities to KB entries via cascade matching strategy
- Outputs structured, normalized entity data with confidence scores

Note: This pipeline assumes KBManager is pre-populated; run kg_builder.py first
if starting from scratch.
"""

# =============================================================================
# Imports & Configuration
# =============================================================================
import json
import sys
import logging
from collections import defaultdict
from datetime import datetime
from tqdm import tqdm
from typing import List, Dict, Tuple, Any, Callable, Set
from pathlib import Path

import spacy
from spacy.language import Language
from spacy.kb import Candidate
from spacy.tokens import Doc, Span

# Local Modules
# Resolve project root dynamically to support flexible deployment without hardcoded paths.
_project_root: Path = Path(__file__).resolve().parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.append(str(_project_root))

from data.kg.models import NormalizedEntity
from data.kg.kb_manager import KBManager
from utils.setup_utils import load_config, setup_logger


# =============================================================================
# Span Extensions Registration (Module Level - Run Once)
# =============================================================================


def _register_span_extensions() -> None:
    """
    Register custom spaCy Span extensions for knowledge base linking metadata.

    Extensions are registered at module load time to ensure they are available
    before any pipeline component attempts to access them. Uses force=True to
    handle hot-reload scenarios during development.

    Registered attributes:
        kb_id_: Unique identifier from the knowledge base (e.g., Wikidata QID).
        confidence: Linking confidence score ranging from 0.0 to 1.0.
        match_type: Strategy used for matching ('exact', 'fuzzy', or None).
    """
    if not Span.has_extension("kb_id_"):
        Span.set_extension("kb_id_", default=None, force=True)
    if not Span.has_extension("confidence"):
        Span.set_extension("confidence", default=0.0, force=True)
    if not Span.has_extension("match_type"):
        Span.set_extension("match_type", default=None, force=True)


# Register extensions at module load to ensure availability before pipeline execution.
_register_span_extensions()


# =============================================================================
# Custom Pipeline Components
# =============================================================================


@Language.component("entire_doc_entity")
def entire_doc_entity(doc):
    """
    Assign the entire document as a single ORG entity for injection-based normalization.

    This component is used in specialized normalization workflows where the full
    document text should be treated as a single entity for KB linking, typically
    for sentiment or holdings injection scenarios.

    Args:
        doc: spaCy Doc object to process.

    Returns:
        Doc with a single ORG-labeled Span covering the entire text.

    Note:
        This overrides any existing entity annotations; use only in controlled
        injection workflows where this behavior is intentional.
    """
    # Treat entire document as single ORG entity for injection-based normalization workflows.
    full_span = Span(doc, 0, len(doc), label="ORG")
    doc.set_ents([full_span])
    return doc


# =============================================================================
# Linker Component Factory (Module Level - Register Once)
# =============================================================================


@Language.factory("finance_linker")
def create_finance_linker(nlp: Language, name: str) -> Callable[[Doc], Doc]:
    """
    Factory function for creating a finance-specific entity linker component.

    Implements a cascade matching strategy to balance precision and recall:
    1. Exact match on normalized entity text (primary, high-precision)
    2. Fuzzy match fallback (optional, lower confidence threshold)

    Args:
        nlp: The spaCy Language object this component will be added to.
        name: Component name as registered in the pipeline.

    Returns:
        Callable that processes Doc objects and attaches KB linking metadata.

    Note:
        Configuration is loaded once at component initialization for efficiency.
        Ensure kg_config.yaml is available at the expected path before pipeline startup.
    """

    # -------------------------------------------------------------------------
    # Initialization Scope (Runs once per pipeline initialization)
    # -------------------------------------------------------------------------

    # Load configuration with graceful degradation if file is missing.
    try:
        current_file = Path(__file__).resolve()
        main_dir_path = current_file.parent.parent.parent.parent
        config_path = main_dir_path / "config" / "kg_config.yaml"

        if config_path.exists():
            config = load_config(config_path)

            NER_LABELS = config["ner_param"]["ner_labels"]
            # Pre-compute excluded terms as lowercase set for O(1) membership testing.
            EXCLUDED_TERMS: Set[str] = {
                term.lower().strip(".") for term in config["ner_param"]["excluded_terms"]
            }

            logs_dir = main_dir_path / config["storage"]["logs_dir"] / "finance_linker.log"
            logger = setup_logger(__name__, logs_dir)
        else:
            # Log warning but continue; component will gracefully skip linking.
            logger = logging.getLogger(__name__)
            logger.warning(f"Config not found: {config_path}")
    except Exception as e:
        logger = logging.getLogger(__name__)
        logger.error(f"Config load failed: {e}")
        # Fallback to empty sets to prevent runtime errors during linking attempts.
        NER_LABELS = []
        EXCLUDED_TERMS = set()

    def clean_entity_span(ent: Span) -> Tuple[Span, str]:
        """
        Remove boilerplate terms from entity spans by adjusting token boundaries.

        Financial text often contains entity mentions prefixed/suffixed with
        generic terms (e.g., "the Company", "Inc.", "Ltd."). This function
        trims such terms to improve KB matching accuracy.

        Args:
            ent: Original spaCy Span entity to clean.

        Returns:
            Tuple of (new_span, cleaned_text). Returns original span if
            cleaning would result in empty entity or boundary errors.

        Note:
            Uses strip('.') to handle abbreviated terms consistently.
            Boundary validation prevents IndexError on malformed spans.
        """
        doc = ent.doc
        tokens = list(ent)

        if not tokens:
            return ent, ent.text

        # Remove excluded prefix terms to isolate core entity mention.
        new_start_idx = ent.start
        for i, token in enumerate(tokens):
            token_text = token.text.lower().strip(".")
            if token_text in EXCLUDED_TERMS:
                new_start_idx = ent.start + i + 1
            else:
                break

        # Remove excluded suffix terms to isolate core entity mention.
        new_end_idx = ent.end
        for i, token in enumerate(reversed(tokens)):
            token_text = token.text.lower().strip(".")
            if token_text in EXCLUDED_TERMS:
                new_end_idx = ent.end - (i + 1)
            else:
                break

        # Validate that cleaning produced a non-empty span.
        if new_start_idx >= new_end_idx:
            return ent, ""

        try:
            new_span = Span(doc, new_start_idx, new_end_idx, label=ent.label_)
            return new_span, new_span.text
        except (IndexError, ValueError) as e:
            # Preserve original entity if span reconstruction fails to avoid data loss.
            return ent, ent.text

    # -------------------------------------------------------------------------
    # Component Scope (Runs per document)
    # -------------------------------------------------------------------------

    def finance_linker(doc: Doc) -> Doc:
        """
        Process a Doc to link detected entities to knowledge base entries.

        Applies cascade matching: exact match first, then optional fuzzy fallback.
        Attaches linking metadata to Span extensions for downstream consumption.

        Args:
            doc: spaCy Doc object with pre-computed NER annotations.

        Returns:
            Same Doc object with updated entity metadata in Span extensions.

        Note:
            Entities not matching any KB entry retain None for kb_id_ and
            confidence=0.0, allowing downstream logic to filter unlinked items.
        """
        active_kb_manager = getattr(nlp, "kb_manager", None)
        if not active_kb_manager or not active_kb_manager.kb:
            # Skip linking if KB not available; NER results remain valid for downstream use.
            return doc

        if not NER_LABELS:
            # No target labels configured; skip processing to avoid unnecessary work.
            return doc

        new_ents: List[Span] = []

        for ent in doc.ents:
            if ent.label_ not in NER_LABELS:
                continue

            # Clean entity text to improve KB matching accuracy by removing boilerplate.
            ent, cleaned_text = clean_entity_span(ent)

            if not cleaned_text:
                # Skip entities that become empty after cleaning to avoid invalid matches.
                continue

            new_ents.append(ent)

            # Clear previous linking state to ensure fresh match attempt for this entity.
            ent._.kb_id_ = None
            ent._.confidence = 0.0
            ent._.match_type = None

            # Generate search keys in priority order for cascade lookup strategy.
            search_keys = [ent.text.lower().strip()]

            matched = False
            for key in search_keys:
                candidates = active_kb_manager.kb.get_alias_candidates(key)

                if candidates:
                    # Handle both Candidate objects (spaCy KB) and tuple format for flexibility.
                    if isinstance(candidates[0], Candidate):
                        best_candidate = max(candidates, key=lambda c: c.prior_prob)
                        base_prob = float(best_candidate.prior_prob)
                        ent._.kb_id_ = best_candidate.entity_
                        ent._.match_type = "exact"
                    else:
                        base_prob = float(candidates[1])
                        ent._.kb_id_ = candidates[0]
                        ent._.match_type = "fuzzy"

                    ent._.confidence = base_prob
                    matched = True
                    break

            if not matched:
                # Debug-level logging avoids noise in production while aiding troubleshooting.
                logger.debug(f"No link found for '{ent.text}' (Keys tried: {search_keys})")

        # Update doc.ents with filtered/modified entities; mark others as outside for clarity.
        doc.set_ents(new_ents, default="outside")

        return doc

    return finance_linker


# =============================================================================
# Entity Normalization Pipeline
# =============================================================================


class NERPipeline:
    """
    Orchestrates end-to-end NER and entity normalization workflow.

    Responsibilities:
    - Load and configure spaCy model with custom linker component
    - Manage knowledge base initialization and validation
    - Process input texts in memory-efficient batches
    - Format and persist normalized entity output as JSONL

    Note:
        Pipeline assumes configuration file specifies valid paths and parameters.
        Validate config before instantiation to fail fast on misconfiguration.
    """

    def __init__(self, config_path: Path) -> None:
        """
        Initialize pipeline components and load configuration.

        Args:
            config_path: Path to YAML configuration file with pipeline parameters.

        Raises:
            ValueError: If specified spaCy model lacks required NER component.
            FileNotFoundError: If config_path does not exist.

        Note:
            KB is loaded during initialization; ensure sufficient memory for
            large knowledge bases. Consider lazy-loading for resource-constrained
            environments.
        """
        self.config = load_config(config_path)

        self.inference: bool = self.config["ner_param"]["inference"]

        model_name = self.config["ner_param"]["model_name"]
        self.disabled_pipes = self.config["ner_param"]["disabled_pipes"]
        self.batch_size = self.config["ner_param"]["batch_size"]
        self.n_process = self.config["ner_param"]["n_process"]
        self.ner_labels = self.config["ner_param"]["ner_labels"]

        self.to_process: int = self.config["ner_param"]["to_process"]
        self.to_parse_batch: int = self.config["ner_param"]["to_parse_batch"]
        self.curr_batch: int = self.config["ner_param"]["curr_batch"]

        # Setup logging with file handler for persistent audit trail and debugging.
        current_file = Path(__file__).resolve()
        main_dir_path = current_file.parent.parent.parent.parent

        if not self.inference:
            self.kg_news_data_path: Path = (
                main_dir_path / self.config["storage"]["kg_news_data_path"]
            )
            self.ner_data_path: Path = main_dir_path / self.config["storage"]["ner_data_path"]

        elif self.inference:
            self.kg_news_data_path: Path = (
                main_dir_path / self.config["storage"]["news_infer_data_path"]
            )
            self.ner_data_path: Path = main_dir_path / self.config["storage"]["ner_infer_data_path"]

        logs_dir = main_dir_path / self.config["storage"]["logs_dir"] / "ner.log"
        self.logger = setup_logger(__name__, logs_dir)

        self.logger.info(f"Loading spaCy model: {model_name}")
        self.nlp = spacy.load(model_name, exclude=self.disabled_pipes)

        if "ner" not in self.nlp.pipe_names:
            raise ValueError(f"Model '{model_name}' missing NER component")

        # Initialize and attach KB manager for linker component access.
        kb_manager = KBManager(self.nlp, config_path)
        self.nlp.kb_manager = kb_manager
        self.nlp.kb_manager.load_to_spacy_kb()

        # Validate KB integrity before proceeding with pipeline execution.
        if not self.nlp.kb_manager.validate_kb():
            self.logger.warning("Knowledge Base validation failed - linking will be disabled")

        # Add custom linker component after NER to ensure entity annotations exist.
        if "finance_linker" not in self.nlp.pipe_names:
            self.nlp.add_pipe("finance_linker", after="ner")

        # Log KB statistics for monitoring and debugging pipeline behavior.
        self.nlp.kb_manager.log_kb_stats()
        self.logger.info("Pipeline initialization complete")

    def process_batch(self, texts: List[str]) -> List[List[NormalizedEntity]]:
        """
        Process a batch of texts through the NER and linking pipeline.

        Uses spaCy's nlp.pipe for efficient parallel processing. Progress
        reporting respects logger level to avoid console spam in production.

        Args:
            texts: List of input text strings to process.

        Returns:
            List of lists, where each inner list contains NormalizedEntity
            objects for the corresponding input text.

        Raises:
            RuntimeError: If knowledge base not loaded before calling this method.
        """
        if self.nlp.kb_manager.kb is None:
            raise RuntimeError("KnowledgeBase not loaded. Call load_to_spacy_kb first.")

        entries_list = []

        # Progress bar only shown if INFO-level logging is enabled to reduce production noise.
        for doc in tqdm(
            self.nlp.pipe(
                texts,
                batch_size=self.batch_size,
                n_process=self.n_process,
                disable=self.disabled_pipes,
            ),
            total=len(texts),
            desc="NER+Linking",
            unit="doc",
            leave=False,
            disable=not self.logger.isEnabledFor(logging.INFO),
        ):
            entries_list.append(self._extract_entities(doc))

        return entries_list

    def _extract_entities(self, doc: Doc) -> List[NormalizedEntity]:
        """
        Extract and normalize entities from a processed spaCy Doc.

        Filters entities by configured label types and constructs NormalizedEntity
        objects with linking metadata from Span extensions.

        Args:
            doc: spaCy Doc with NER annotations and KB linking metadata.

        Returns:
            List of NormalizedEntity objects representing linked/unlinked entities.
        """
        entities: List[NormalizedEntity] = []

        for ent in doc.ents:
            if ent.label_ not in self.ner_labels:
                continue

            kb_id = getattr(ent._, "kb_id_")
            confidence = getattr(ent._, "confidence")
            match_type = getattr(ent._, "match_type")

            kb_name = self.nlp.kb_manager.get_entity_info(kb_id) if kb_id else None

            normalized = NormalizedEntity(
                text=ent.text,
                label=ent.label_,
                start_char=ent.start_char,
                end_char=ent.end_char,
                kb_id=kb_id,
                kb_name=kb_name,
                kb_description=match_type if match_type else "unlinked",
                confidence=float(confidence),
                source="kb" if kb_id else "unlinked",
            )
            entities.append(normalized)

        return entities

    def run_pipeline(self) -> None:
        """
        Execute the full NER and normalization workflow with batch processing.

        Reads JSONL input, processes texts in configurable batches to manage
        memory usage, and writes filtered results incrementally to avoid
        holding entire dataset in memory.

        Note:
            Only records with >1 distinct normalized entity are written to
            output to reduce noise in downstream knowledge graph construction.
            Malformed JSON lines are logged and skipped to maintain pipeline
            resilience against data quality issues.
        """
        if self.config["ner_param"]["inject_norm"]:
            self.run_injection_normalization()
            return

        parsed_count: int = 0
        processed_rows: int = 0
        texts: List[str] | Dict[str, str] = []

        try:
            with self.kg_news_data_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue

                    try:
                        record: Dict[str, Any] = json.loads(line)
                        if text := record.get("text"):
                            if not self.inference:
                                texts.append(text)
                            elif self.inference:
                                texts.append(record)

                            parsed_count += 1
                            processed_rows += 1

                            if parsed_count >= self.to_parse_batch:
                                if not self.inference:
                                    results: List[List[NormalizedEntity]] = self.process_batch(
                                        texts
                                    )
                                    formatted = self._format_results(texts, results)
                                    self._write_results(formatted)

                                    self.curr_batch += 1
                                    self.logger.info(
                                        f"Batch of {self.to_parse_batch} complete. Batch {self.curr_batch}"
                                    )

                                    texts = []
                                    parsed_count = 0

                                elif self.inference:
                                    # Date-boundary aware processing with grouped output.
                                    completed_groups, pending_texts = (
                                        self._partition_by_date_boundary(texts)
                                    )

                                    if completed_groups:
                                        # Process: pass grouped texts directly, get grouped results.
                                        results = self.process_batch(
                                            [
                                                entry.get("text")
                                                for entries in completed_groups.values()
                                                for entry in entries
                                            ]
                                        )
                                        formatted = self._format_results(completed_groups, results)
                                        self._write_results(formatted)

                                        self.curr_batch += 1
                                        self.logger.info(
                                            f"Batch of {self.to_parse_batch} complete. Batch {self.curr_batch}"
                                        )

                                    # Retain pending for continuity.
                                    texts = pending_texts
                                    parsed_count = 0

                    except json.JSONDecodeError as e:
                        # Log and skip malformed records to maintain pipeline resilience.
                        self.logger.warning(f"Invalid JSON at {self.kg_news_data_path.name}: {e}")
                        continue

                    # Respect processing limit if configured (negative = unlimited).
                    if self.to_process >= 0 and processed_rows > self.to_process:
                        self.logger.info(f"Reached processing limit of {self.to_process} rows")
                        break

            if texts:
                if not self.inference:
                    results: List[List[NormalizedEntity]] = self.process_batch(texts)
                    formatted = self._format_results(texts, results)
                    self._write_results(formatted)

                    self.curr_batch += 1
                    self.logger.info(f"Batch of {len(texts)} complete. Batch {self.curr_batch}")

                elif self.inference:
                    # Date-boundary aware processing with grouped output.
                    completed_groups, pending_texts = self._partition_by_date_boundary(texts)

                    if completed_groups:
                        # Process: pass grouped texts directly, get grouped results.
                        results = self.process_batch(
                            [
                                entry.get("text")
                                for entries in completed_groups.values()
                                for entry in entries
                            ]
                        )
                        formatted = self._format_results(completed_groups, results)
                        self._write_results(formatted)

                        self.curr_batch += 1
                        self.logger.info(
                            f"Batch of {len(texts) - len(pending_texts)} complete. Batch {self.curr_batch}"
                        )

                    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

                    for entry in pending_texts:
                        date_key = self._parse_date_key(entry.get("date"))
                        if date_key is None:
                            continue
                        grouped[date_key].append(entry)

                    # Process: pass grouped texts directly, get grouped results.
                    results = self.process_batch(
                        [entry.get("text") for entries in grouped.values() for entry in entries]
                    )
                    formatted = self._format_results(grouped, results)
                    self._write_results(formatted)

                    self.curr_batch += 1
                    self.logger.info(
                        f"Batch of {len(pending_texts)} complete. Batch {self.curr_batch}"
                    )

                self.logger.info(f"Final batch of {len(texts)} processed. ")

        except OSError as e:
            self.logger.error(f"Failed to read {self.kg_news_data_path}: {e}")
            raise

    def run_injection_normalization(self):
        """
        Execute entity normalization for injection-based workflows (sentiment/holdings).

        This specialized mode processes pre-extracted entity mentions from sentiment
        analysis or holdings data, normalizing them against the knowledge base for
        consistent entity resolution across downstream tasks.

        Supported injection types:
            - "senti": Normalize entity mentions in sentiment analysis output,
              mapping raw entity text to KB IDs while preserving sentiment scores.
            - "holdings": Normalize ticker symbols in holdings data to canonical
              KB identifiers, enabling cross-referencing with financial knowledge graphs.

        Note:
            This method modifies the pipeline by adding the entire_doc_entity
            component and extending disabled pipes. Ensure this is only called
            when injection normalization is explicitly configured.
        """
        # Add custom linker component after NER to ensure entity annotations exist.
        if "entire_doc_entity" not in self.nlp.pipe_names:
            self.nlp.add_pipe("entire_doc_entity", first=True)

        self.disabled_pipes.extend(self.config["ner_param"]["norm_d_pipes"])

        # Setup logging with file handler for persistent audit trail and debugging.
        current_file = Path(__file__).resolve()
        main_dir_path = current_file.parent.parent.parent.parent

        inject_file = self.config["ner_param"]["inject_file"]

        if inject_file == "senti":
            normalize_path: Path = main_dir_path / self.config["storage"]["sentiment_path"]
            output_path: Path = main_dir_path / self.config["storage"]["sentiment_pro_path"]

            records = []
            entities = []
            ent_count = []
            parsed_count = 0

            with normalize_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue

                    record: Dict[str, Any] = json.loads(line)
                    ent: Dict[str, dict] = record["entity_sentiments"]

                    records.append(record)
                    entities.extend(ent.keys())
                    ent_count.append(len(ent.keys()))

                    parsed_count += 1

                    if parsed_count >= ((self.to_parse_batch) // 50):
                        rows = []
                        results: List[List[NormalizedEntity]] = self.process_batch(entities)

                        pointer = 0
                        for record, count in zip(records, ent_count):
                            row = {"date": record["date"], "entity_sentiments": {}}
                            ent = record["entity_sentiments"]

                            for i in range(count):
                                idx = pointer + i

                                if (
                                    len(results[idx]) == 1
                                    and hasattr(results[idx][0], "kb_id")
                                    and results[idx][0].kb_id
                                ):
                                    row["entity_sentiments"][results[idx][0].kb_id] = ent[
                                        entities[idx]
                                    ]["score"]

                            pointer += count
                            rows.append(row)

                        with output_path.open("a", encoding="utf-8") as f:
                            for row in rows:
                                f.write(json.dumps(row, ensure_ascii=False) + "\n")

                        self.curr_batch += 1
                        self.logger.info(
                            f"Batch of {self.to_parse_batch} complete. Batch {self.curr_batch}"
                        )

                        parsed_count = 0
                        records = []
                        entities = []
                        ent_count = []

            if entities:
                rows = []
                results: List[List[NormalizedEntity]] = self.process_batch(entities)

                pointer = 0
                for record, count in zip(records, ent_count):
                    row = {"date": record["date"], "entity_sentiments": {}}
                    ent = record["entity_sentiments"]

                    for i in range(count):
                        idx = pointer + i

                        if (
                            len(results[idx]) == 1
                            and hasattr(results[idx][0], "kb_id")
                            and results[idx][0].kb_id
                        ):
                            row["entity_sentiments"][results[idx][0].kb_id] = ent[entities[idx]][
                                "score"
                            ]

                    pointer += count
                    rows.append(row)

                with output_path.open("a", encoding="utf-8") as f:
                    for row in rows:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")

                self.logger.info(
                    f"Batch of {self.to_parse_batch} complete. Batch {self.curr_batch}"
                )

        elif inject_file == "holdings":
            normalize_dir: Path = main_dir_path / self.config["storage"]["holdings_dir"]
            final_dir: Path = main_dir_path / self.config["storage"]["holdings_fin_dir"]
            output_path: Path = main_dir_path / self.config["storage"]["holdings_pro_path"]

            jsonl_files = list(normalize_dir.glob("*.jsonl"))

            raw_holdings: Set[str] = set()
            processed_holdings: List[str] = []
            holdings_map: Dict[str, str] = {}

            for file in jsonl_files:
                with file.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue

                        record: Dict[str, Any] = json.loads(line)
                        raw_holdings.add(record["symbol"])

            self.logger.info(f"Holdings of {len(list(raw_holdings))} loaded.")

            results: List[List[NormalizedEntity]] = self.process_batch(list(raw_holdings))

            for result in results:
                if len(result) == 1 and hasattr(result[0], "kb_id") and result[0].kb_id:
                    processed_holdings.append(result[0].kb_id)
                    holdings_map[result[0].text] = result[0].kb_id

            self.logger.info(f"Holdings of {len(list(processed_holdings))} mapped.")

            with output_path.open("w", encoding="utf-8") as f:
                f.write(json.dumps(processed_holdings, ensure_ascii=False) + "\n")

            for file in jsonl_files:
                w_file: Path = final_dir / file.name
                h_map: Dict[str, float] = {}
                with file.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue

                        record: Dict[str, Any] = json.loads(line)

                        if record["symbol"] in holdings_map:
                            h_map[holdings_map[record["symbol"]]] = float(record["weight"])

                with w_file.open("w", encoding="utf-8") as f:
                    f.write(json.dumps(h_map, ensure_ascii=False) + "\n")

    def _partition_by_date_boundary(
        self, texts: List[Dict[str, Any]]
    ) -> Tuple[Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]]]:
        """
        Partition texts into completed date groups and pending texts for the last date.

        Args:
            texts: List of dictionaries containing text entries with date metadata.

        Returns:
            Tuple[completed_groups, pending_texts]:
                - completed_groups: Dictionary mapping date keys to lists of text dictionaries ready for processing.
                - pending_texts: List of text dictionaries for the last date to carry forward.
        """
        if not texts:
            return {}, []

        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        date_order: List[str] = []

        for entry in texts:
            date_key = self._parse_date_key(entry.get("date"))
            if date_key is None:
                continue
            if date_key not in grouped:
                date_order.append(date_key)
            grouped[date_key].append(entry)

        if len(date_order) < 2:
            return {}, texts

        completed = {date: grouped[date] for date in date_order[:-1]}
        pending = grouped[date_order[-1]]

        return completed, pending

    def _parse_date_key(self, date_str: str) -> str:
        """
        Extract YYYY-MM-DD from ISO 8601 datetime string.

        Handles 'Z' suffix and timezone-aware strings for consistent date keying.

        Args:
            date_str: ISO 8601 formatted datetime string.

        Returns:
            Date key in YYYY-MM-DD format, or 'unknown' if parsing fails.
        """
        if not date_str:
            return "unknown"
        # Normalize 'Z' to '+00:00' for fromisoformat() compatibility (Python <3.11).
        normalized = date_str.replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(normalized)
            return dt.date().isoformat()  # Returns "YYYY-MM-DD"
        except (ValueError, AttributeError):
            # Fallback: simple string slice for well-formed ISO dates.
            return date_str[:10] if len(date_str) >= 10 else "unknown"

    def _format_results(
        self,
        texts: List[str] | Dict[str, List[Dict[str, Any]]],
        results: List[List[NormalizedEntity]],
    ) -> List[Dict[str, Any]] | List[Dict[str, Any]]:
        """
        Filter and format pipeline results for JSONL output.

        Args:
            texts: Either list of text strings (flat mode) or dictionary mapping dates to lists of entries (inference mode).
            results: List of entity lists from process_batch().

        Returns:
            List of dictionaries formatted for JSONL output, either flat or grouped by date.
        """
        if not self.inference:
            # Original flat-mode logic.
            output: List[Dict[str, Any]] = []

            for text, entities in zip(texts, results):
                # Filter to entities with valid KB identifiers for normalization.
                valid_entities = [e for e in entities if hasattr(e, "kb_id") and e.kb_id]

                # Deduplicate by KB ID to prevent redundant entity representations.
                seen_ids: set[str] = set()
                unique_entities: list = []
                for entity in valid_entities:
                    if entity.kb_id not in seen_ids:
                        seen_ids.add(entity.kb_id)
                        unique_entities.append(entity)

                # Only include records with >1 distinct normalized entity.
                if len(unique_entities) > 1:
                    output.append(
                        {
                            "text": text,
                            "entities": [
                                {
                                    "name": ent.text,
                                    "id": ent.kb_id,
                                    "type": ent.label,
                                    "start": ent.start_char,
                                    "end": ent.end_char,
                                }
                                for ent in unique_entities
                            ],
                        }
                    )

            return output

        elif self.inference:
            output: List[Dict[str, Any]] = []

            # results
            idx = 0
            for date, entries in texts.items():
                date_outputs: List[dict] = []
                for entry in entries:
                    # Filter to entities with valid KB identifiers for normalization.
                    valid_entities = [e for e in results[idx] if hasattr(e, "kb_id") and e.kb_id]
                    idx += 1

                    # Deduplicate by KB ID to prevent redundant entity representations.
                    seen_ids: set[str] = set()
                    unique_entities: list = []
                    for entity in valid_entities:
                        if entity.kb_id not in seen_ids:
                            seen_ids.add(entity.kb_id)
                            unique_entities.append(entity)

                    # Only include records with >1 distinct normalized entity.
                    if len(unique_entities) > 1:
                        date_outputs.append(
                            {
                                "text": entry.get("text"),
                                "entities": [
                                    {
                                        "name": ent.text,
                                        "id": ent.kb_id,
                                        "type": ent.label,
                                        "start": ent.start_char,
                                        "end": ent.end_char,
                                    }
                                    for ent in unique_entities
                                ],
                            }
                        )

                output.append({"date": date, "records": date_outputs})

            return output

    def _write_results(
        self, records: List[Dict[str, Any]] | Dict[str, List[Dict[str, Any]]]
    ) -> None:
        """
        Append formatted records to JSONL output file.

        Args:
            records: List of dictionaries for flat mode, or dictionary mapping dates to lists of records for grouped mode.
        """
        try:
            self.ner_data_path.parent.mkdir(parents=True, exist_ok=True)

            with self.ner_data_path.open("a", encoding="utf-8") as f:
                for record in records:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

        except OSError as e:
            self.logger.error(f"Failed to write output to {self.ner_data_path}: {e}")
            raise