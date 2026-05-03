"""
Knowledge Base module for entity linking with fuzzy matching support.

Provides a spaCy-compatible Knowledge Base that extends exact-match lookup
with configurable fuzzy string matching, enabling robust entity resolution
when input text varies from canonical aliases.

Typical usage:
    1. Build KB cache from source JSONL via KBManager.build_kb()
    2. Load into spaCy pipeline via KBManager.load_to_spacy_kb()
    3. Query candidates via kb.get_alias_candidates(span_text)
"""

# =============================================================================
# Imports & Configuration
# =============================================================================

import sys
import json
from logging import Logger
from typing import List, Dict, Optional, Any
from pathlib import Path

import spacy
from spacy.kb import InMemoryLookupKB, Candidate
from spacy.tokens import Span
from spacy.vocab import Vocab

from rapidfuzz import process, fuzz
import numpy as np

# Local Modules - Modify Python path to enable relative imports from project root.
# This ensures consistent module resolution regardless of execution context or working directory.
_project_root: Path = Path(__file__).resolve().parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.append(str(_project_root))

from utils.setup_utils import load_config, setup_logger


# =============================================================================
# Span Extensions Registration (Module Level - Run Once)
# =============================================================================


def _register_span_extensions() -> None:
    """
    Register custom span extensions for KB linking at module load time.

    Extensions registered:
        - kb_id_: Stores the knowledge base identifier for linked entities
        - confidence: Stores the confidence score of the entity link (0.0-1.0)
        - match_type: Stores the type of match used (exact, fuzzy, etc.)

    Note:
        Uses force=True to allow re-registration during development/testing
        without raising extension-already-exists errors.
    """
    if not Span.has_extension("kb_id_"):
        Span.set_extension("kb_id_", default=None, force=True)
    if not Span.has_extension("confidence"):
        Span.set_extension("confidence", default=0.0, force=True)
    if not Span.has_extension("match_type"):
        Span.set_extension("match_type", default=None)


# Register extensions at module import to ensure availability for downstream code.
_register_span_extensions()


class FuzzyInMemKB(InMemoryLookupKB):
    """
    Custom Knowledge Base with fuzzy matching capabilities.

    Extends spaCy's InMemoryLookupKB to support fuzzy string matching
    for entity linking when exact matches are not found.

    Attributes:
        pri_fuzzy_thres: Primary fuzzy match threshold (initial filtering)
        sec_fuzzy_thres: Secondary fuzzy match threshold (final validation)
        confidence_thres: Minimum confidence score for accepting matches
    """

    def __init__(self, vocab, entity_vector_length, pri_fuzzy_thres, sec_fuzzy_thres):
        """
        Initialize the fuzzy knowledge base.

        Args:
            vocab: spaCy vocabulary object
            entity_vector_length: Dimension of entity vectors
            pri_fuzzy_thres: Primary threshold for fuzzy matching (0-100)
            sec_fuzzy_thres: Secondary threshold for final match validation (0-100)
        """
        super().__init__(vocab, entity_vector_length)

        self.pri_fuzzy_thres = pri_fuzzy_thres
        self.sec_fuzzy_thres = sec_fuzzy_thres

        # Maintain separate alias index for fuzzy searches while preserving
        # parent class O(1) exact lookup performance via inheritance.
        self._all_aliases: List[str] = []
        self._alias_to_kb_id_map: Dict[str, str] = {}

    def add_alias(self, alias, entities, probabilities):
        """
        Add an alias to the knowledge base with associated entities.

        Args:
            alias: The alias string to add
            entities: List of KB IDs this alias maps to
            probabilities: List of probabilities for each entity mapping

        Note:
            Alias is padded with spaces to enforce word boundary detection
            during fuzzy matching, reducing false positives from substring matches.
        """
        # Delegate to parent for exact-match storage and retrieval.
        super().add_alias(alias, entities, probabilities)

        # Pad alias for consistent boundary-aware fuzzy matching.
        alias: str = " " + alias + " "
        self._all_aliases.append(alias)
        self._alias_to_kb_id_map[alias] = entities[0]

    def get_alias_candidates(self, key: str) -> List[Candidate] | tuple[str, float] | None:
        """
        Retrieve candidate entities for a given text span.

        Matching strategy (in order):
            1. Exact match (fastest)
            2. Fuzzy match with primary threshold
            3. Tie-breaking with secondary scoring if multiple matches

        Args:
            key: The text span to match against the KB

        Returns:
            List of Candidate objects, tuple of (kb_id, prior_prob), or None
        """
        # Normalize possessive forms to improve matching across variant surface forms.
        # Note: Simple string replacement may over-strip valid words ending in 's';
        # consider NER-aware preprocessing for production scenarios requiring higher precision.
        if "'s" in key.lower() or "s" in key.lower():
            key = key.replace("'s", "")
            key = key.replace("s", "")

        # Attempt exact match first for optimal performance.
        candidates = super().get_alias_candidates(key)
        if candidates:
            return candidates

        # Pad query for consistent boundary-aware fuzzy matching.
        key = " " + key + " "

        # Fallback to fuzzy matching using partial_ratio to handle substring queries
        # against longer canonical aliases (e.g., "obama" matching "barack obama").
        matches = process.extract(
            query=key,
            choices=self._all_aliases,
            scorer=fuzz.partial_ratio,
            limit=15,
            score_cutoff=self.pri_fuzzy_thres,
        )

        alias = None
        num_matches: int = len(matches)
        key_length: int = len(key)

        # Apply tie-breaking: re-rank matches with identical primary scores using
        # stricter fuzz.ratio to select the most character-aligned candidate.
        for i in range(num_matches):
            # Exclude aliases shorter than query to prevent inappropriate matches.
            if key_length <= len(matches[i][0]):

                # Final candidate in results - apply confidence threshold check.
                if i == num_matches - 1:
                    if self._confidence_thres_chk(matches[i]):
                        alias = matches[i]
                    break

                # Current match strictly exceeds next - select if it passes confidence check.
                if matches[i][1] > matches[i + 1][1]:
                    if self._confidence_thres_chk(matches[i]):
                        alias = matches[i]
                    break

                # Detect tie and gather all equally-scoring candidates for secondary evaluation.
                elif matches[i][1] == matches[i + 1][1]:
                    curr_search_alias: List[str] = []

                    # Collect all aliases sharing the current primary score.
                    for d in range(i, num_matches):
                        if matches[i][1] == matches[d][1]:
                            curr_search_alias.append(matches[d][0])
                        elif matches[i][1] > matches[d][1]:
                            break

                    # Single tied candidate - apply confidence check directly.
                    if len(curr_search_alias) == 1:
                        if self._confidence_thres_chk(matches[i]):
                            alias = matches[i]
                        break

                    # Multiple tied candidates - re-score with stricter fuzz.ratio for finer discrimination.
                    matches = process.extract(key, curr_search_alias, scorer=fuzz.ratio, limit=1)

                    if self._confidence_thres_chk(matches[0]):
                        alias = matches[0]
                    break

        # Return normalized result if valid match found.
        if alias:
            kb_id: str | None = self._alias_to_kb_id_map.get(alias[0])

            if kb_id:
                # Convert fuzzy score (0-100) to prior probability (0-1) for spaCy compatibility.
                prior = alias[1] / 100.0
                return (kb_id, prior)

        return None

    def _confidence_thres_chk(self, match) -> bool:
        """
        Validate if a match meets the secondary confidence threshold.

        Args:
            match: Tuple of (alias_string, score) from fuzzy matching

        Returns:
            True if score exceeds secondary threshold, False otherwise
        """
        return match[1] > self.sec_fuzzy_thres


# =============================================================================
# Knowledge Base Manager
# =============================================================================


class KBManager:
    """
    Manages the creation, loading, and querying of the Knowledge Base.

    Responsibilities:
        - Local JSONL cache storage for fast lookups
        - Integration with spaCy's KnowledgeBase system
        - Entity and alias caching for runtime performance

    Workflow:
        1. build_kb() - Load entities from source JSONL and create cache files
        2. load_to_spacy_kb() - Load cached data into spaCy KB for linking
        3. get_entity_info() - Retrieve entity details by KB ID
        4. validate_kb() - Verify KB is properly initialized
    """

    def __init__(self, nlp: spacy.Language, config_path: str):
        """
        Initialize the Knowledge Base Manager.

        Args:
            nlp: spaCy Language pipeline object
            config_path: Path to configuration JSON file

        Note:
            Configuration parameters (vector_dim, thresholds, etc.), file paths,
            logger instance, and empty KB/entity cache are initialized here.
        """
        self.config = load_config(config_path)

        self.vector_dim = self.config["ner_param"]["vector_dim"]
        self.disabled_pipes = self.config["ner_param"]["disabled_pipes"]
        self.pri_fuzzy_thres = self.config["ner_param"]["pri_fuzzy_thres"]
        self.sec_fuzzy_thres = self.config["ner_param"]["sec_fuzzy_thres"]

        # Derive absolute paths relative to project root for consistent file access.
        current_file: Path = Path(__file__).resolve()
        main_dir_path: Path = current_file.parent.parent.parent.parent

        self.wikidata_entity_path: Path = (
            main_dir_path / self.config["storage"]["wikidata_entity_path"]
        )
        self.kb_ent_cache_path: Path = main_dir_path / self.config["storage"]["kb_ent_cache_path"]
        self.kb_alias_cache_path: Path = (
            main_dir_path / self.config["storage"]["kb_alias_cache_path"]
        )

        logs_dir: Path = main_dir_path / self.config["storage"]["logs_dir"] / "kb_manager.log"
        self.logger: Logger = setup_logger(__name__, logs_dir)

        self.vocab: Vocab = nlp.vocab
        self.kb: Optional[FuzzyInMemKB] = None
        self._entity_cache: Dict[str, str] = {}

    def build_kb(self) -> None:
        """
        Build the entire Knowledge Base from source JSONL files.

        Process:
            1. Load entity data from Wikidata JSONL source file
            2. Create entity map (KB ID -> canonical name)
            3. Create alias map (alias -> set of KB IDs)
            4. Write both maps to separate JSONL cache files

        Output Files:
            - kb_ent_cache_path: Entity ID and name mappings
            - kb_alias_cache_path: Alias to KB ID mappings with probabilities

        Note:
            Probabilities are evenly distributed when alias maps to multiple entities,
            reflecting uniform prior belief in the absence of domain-specific weighting.
        """
        self.logger.info("Knowledge Base build to Cache Files")

        try:
            self.logger.info(f"Starting entity load from entity JSONL: {self.wikidata_entity_path}")

            # Validate source file existence early to provide clear failure diagnostics.
            if not self.wikidata_entity_path.exists():
                self.logger.error(f"File does not exist: {self.wikidata_entity_path}")
                return []

            entity_map: Dict[str, str] = {}
            alias_map: Dict[str, set] = {}

            # Parse source JSONL and construct bidirectional mapping structures.
            with open(self.wikidata_entity_path, "r", encoding="utf-8") as ent_f:
                for line in ent_f:
                    if line.strip():
                        curr_line: dict = json.loads(line)

                        kb_id: str = curr_line.get("kb_id", "")
                        name: str = curr_line.get("name", "")
                        aliases: List[str] = curr_line.get("aliases", [])
                        # Include canonical name in alias set to ensure primary entity is always searchable.
                        aliases.append(name)

                        if kb_id and name and aliases:
                            entity_map[kb_id] = name

                            # Build reverse index: alias -> all possible KB IDs using set for deduplication.
                            for alias in aliases:
                                alias: str = alias.strip().lower()

                                if alias in alias_map:
                                    alias_map[alias].add(kb_id)
                                else:
                                    alias_map[alias] = {kb_id}

            self.logger.info(f"Loaded from entity JSONL: {self.wikidata_entity_path}")

            # Persist entity cache for fast ID-to-name resolution at runtime.
            with open(self.kb_ent_cache_path, "w", encoding="utf-8") as ent_cache_f:
                for kb_id, name in entity_map.items():
                    ent_cache_data: Dict[str, str] = {"kb_id": kb_id, "name": name}
                    ent_cache_f.write(json.dumps(ent_cache_data) + "\n")

            self.logger.info(f"Entity map wrote to JSONL cache: {self.kb_ent_cache_path}")

            # Persist alias cache with uniform probability distribution for ambiguous aliases.
            with open(self.kb_alias_cache_path, "w", encoding="utf-8") as alias_cache_f:
                for alias, kb_id in alias_map.items():
                    # Assign equal prior probability when alias maps to multiple entities.
                    p: float = 1 / len(kb_id)
                    probs: List[float] = [p for _ in range(len(kb_id))]

                    alias_cache_data: Dict[str, Any] = {
                        "alias": alias,
                        "kb_id": list(kb_id),
                        "probs": probs,
                    }
                    alias_cache_f.write(json.dumps(alias_cache_data) + "\n")

            self.logger.info(f"Alias map wrote to JSONL cache: {self.kb_alias_cache_path}")

        except Exception as e:
            self.logger.error(
                f"Unexpected error building to cache from {self.wikidata_entity_path}: {e}"
            )

    def load_to_spacy_kb(self) -> None:
        """
        Load entities and aliases from cache files into spaCy KnowledgeBase.

        Process:
            1. Initialize FuzzyInMemKB with configured parameters
            2. Load entity vectors from entity cache (zero vectors as placeholders)
            3. Load alias mappings from alias cache with probabilities
            4. Maintain local entity cache for quick name lookups

        Note:
            Entity vectors are zero-initialized; update with pretrained embeddings if available
            to enable vector-based similarity scoring in downstream components.
        """
        self.logger.info("Loading spaCy KnowledgeBase")

        # Initialize fuzzy KB instance with vocabulary and matching thresholds.
        self.kb = FuzzyInMemKB(
            vocab=self.vocab,
            entity_vector_length=self.vector_dim,
            pri_fuzzy_thres=self.pri_fuzzy_thres,
            sec_fuzzy_thres=self.sec_fuzzy_thres,
        )
        self._entity_cache = {}

        try:
            # Validate cache file existence before loading to avoid silent initialization failures.
            if not self.kb_ent_cache_path.exists():
                self.logger.error(f"File does not exist: {self.kb_ent_cache_path}")
                return

            if not self.kb_alias_cache_path.exists():
                self.logger.error(f"File does not exist: {self.kb_alias_cache_path}")
                return

            # Load entities with zero-initialized vectors as placeholders for future embedding integration.
            self.logger.info(f"Loading entity to KB from : {self.kb_ent_cache_path}")

            counter = 0
            with open(self.kb_ent_cache_path, "r", encoding="utf-8") as ent_cache_f:
                vector = np.zeros(self.vector_dim, dtype="float32")

                for line in ent_cache_f:
                    if line.strip():
                        curr_line: dict = json.loads(line)

                        kb_id: str = curr_line.get("kb_id", "")
                        name: str = curr_line.get("name", "")

                        self.kb.add_entity(entity=kb_id, freq=1, entity_vector=vector)

                        self._entity_cache[kb_id] = name

                    counter += 1
                    # Log progress at 100k intervals to monitor long-running loads without log flooding.
                    if counter % 100000 == 0:
                        self.logger.info(f"Loaded {counter} entities")

            self.logger.info(f"Entity loaded to KB")

            # Load alias mappings with associated probabilities for candidate generation.
            self.logger.info(f"Loading aliases to KB from: {self.kb_alias_cache_path}")

            counter = 0
            with open(self.kb_alias_cache_path, "r", encoding="utf-8") as alias_cache_f:
                for line in alias_cache_f:
                    if line.strip():
                        curr_line: dict = json.loads(line)

                        alias: str = curr_line.get("alias", "")
                        kb_id_list: List[str] = curr_line.get("kb_id", [])
                        probs_list: List[float] = curr_line.get("probs", [])

                        self.kb.add_alias(
                            alias=alias.lower().strip(),
                            entities=kb_id_list,
                            probabilities=probs_list,
                        )

                    counter += 1
                    # Log progress at 100k intervals to monitor long-running loads without log flooding.
                    if counter % 100000 == 0:
                        self.logger.info(f"Loaded {counter} aliases")

        except Exception as e:
            self.logger.error(f"Unexpected error loading KB to spaCy from cache: {e}")

        self.logger.info(f"Loaded {len(self._entity_cache)} entities into spaCy KB")

    def get_entity_info(self, kb_id: str) -> Optional[str]:
        """
        Retrieve canonical entity name by KB ID.

        Args:
            kb_id: The knowledge base identifier (e.g., "Q1234")

        Returns:
            Canonical entity name if found in local cache, None otherwise
        """
        return self._entity_cache.get(kb_id)

    def validate_kb(self) -> bool:
        """
        Validate that the Knowledge Base is properly initialized and loaded.

        Checks:
            - KB object is not None
            - Entity cache contains entries

        Returns:
            True if KB is valid and ready for use, False otherwise
        """
        if self.kb is None:
            return False

        if len(self._entity_cache) == 0:
            return False

        return True

    def log_kb_stats(self) -> None:
        """
        Log knowledge base statistics for monitoring and debugging.

        Output includes:
            - Total number of entities loaded
            - Vector dimension configuration
            - KB load status
        """
        self.logger.info(f"KB Entities: {len(self._entity_cache)}")
        self.logger.info(f"KB Vector dim: {self.vector_dim}")

        if self.kb:
            self.logger.info(f"KB loaded: {self.kb is not None}")