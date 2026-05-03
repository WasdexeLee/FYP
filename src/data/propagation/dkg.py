# =============================================================================
# Dynamic Knowledge Graph Module
# =============================================================================
"""
Time-aware knowledge graph for sentiment propagation across entity relationships.

This module implements a mutable, incremental graph structure that supports
daily triplet updates and temporal sentiment state management. Designed for
financial knowledge graphs where entity sentiment propagates through semantic
relationships over discrete time steps.

Key architectural decisions:
- Temporal isolation ensures no look-ahead bias in sentiment propagation
- Lazy node instantiation minimizes memory footprint for sparse graphs
- NetworkX MultiDiGraph enables relation-type aware propagation algorithms
"""

# =============================================================================
# Imports & Configuration
# =============================================================================

# Standard library imports
# NOTE: sys.path manipulation ensures local module resolution in distributed environments
import sys, json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Set, Union
from logging import Logger

# Third-party dependencies
# NOTE: NetworkX chosen for sparse graph operations and algorithm ecosystem
import networkx as nx

# Local modules
# Resolve project root dynamically to support flexible deployment structures
_project_root: Path = Path(__file__).resolve().parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.append(str(_project_root))

from utils.setup_utils import setup_logger
from data.kg.rel_schema import RelSchema

# =============================================================================
# Data Classes & Type Definitions
# =============================================================================


@dataclass
class NodeFeatures:
    """
    Immutable feature schema for KG nodes with temporal sentiment state.

    Maintains two sentiment states to support temporal propagation workflows:
    historical_sentiment represents the propagated state from previous timestep,
    while current_sentiment holds the raw daily signal pending promotion.

    Attributes:
        entity_id: Canonical identifier (e.g., Wikidata Q-code)
        historical_sentiment: Propagated sentiment carried from t-1 (memory)
        current_sentiment: Raw daily aggregated sentiment signal (updated daily)
    
    Note:
        State transitions must follow strict order: update_current() then
        promote_to_historical() to maintain temporal consistency.
    """

    entity_id: str
    historical_sentiment: float = 0.0
    current_sentiment: float = 0.0

    def update_current(self, score: float) -> None:
        """
        Update current_sentiment with daily aggregated signal.

        Args:
            score: Raw sentiment value to be clipped and assigned
        
        Note:
            Applies clipping via external function to enforce value bounds.
        """
        self.current_sentiment = clip_sentiment(score)

    def promote_to_historical(self) -> None:
        """
        Carry propagated signal to historical state for next timestep.

        Note:
            This method implements the temporal boundary crossing. Call once
            per node per day after propagation completes.
        """
        self.historical_sentiment = self.current_sentiment

    def to_dict(self) -> Dict[str, Union[str, float]]:
        """
        Serialize for logging or debugging.

        Returns:
            Dictionary with rounded sentiment values for readable output.
        """
        return {
            "entity_id": self.entity_id,
            "historical_sentiment": round(self.historical_sentiment, 4),
            "current_sentiment": round(self.current_sentiment, 4),
        }


def clip_sentiment(value: int | float) -> float:
    """
    Clip sentiment value to specified range; handle NaN/inf gracefully.

    Ensures all sentiment values remain within [-1.0, 1.0] bounds for
    numerical stability in downstream propagation algorithms. Invalid
    inputs default to neutral sentiment to prevent error propagation.

    Args:
        value: Raw sentiment score from aggregation pipeline

    Returns:
        Clipped float value within valid bounds, or 0.0 for invalid input

    Note:
        NaN detection uses self-inequality pattern (value != value) for
        compatibility across Python versions and numeric types.
    """
    if not isinstance(value, (int, float)):
        return 0.0  # Default to min on invalid input

    if value != value:  # NaN check
        return 0.0

    bounds = (-1.0, 1.0)
    return max(bounds[0], min(bounds[1], float(value)))


# =============================================================================
# Dynamic Knowledge Graph Class
# =============================================================================


class DynamicKGGraph:
    """
    Mutable, time-aware knowledge graph supporting incremental triplet updates
    and sentiment propagation workflows.

    Design Principles:
    - Strict temporal isolation: historical_sentiment[t] depends only on data ≤ t
    - Lazy node creation: nodes instantiated on first mention to minimize memory
    - Edge-type awareness: relation labels preserved for hybrid propagation
    - Memory-efficient: uses NetworkX for sparse graph operations

    Temporal Workflow:
    1. Load base graph structure (static relationships)
    2. For each date: update_daily_triplets() then update_sentiment_scores()
    3. Run propagation algorithm on current graph state
    4. Call promote_all_to_historical() to advance temporal boundary

    Note:
        This class is NOT thread-safe. Process days sequentially in single thread
        to maintain temporal consistency guarantees.
    """

    def __init__(
        self,
        config: dict,
    ) -> None:
        """
        Initialize graph with base triplets and configuration.

        Args:
            config: Dictionary containing graph settings and storage paths.
                   Expected keys: graph.senti_default, storage.tri_path,
                   storage.logs_dir

        Note:
            Logger initialization occurs here to ensure all subsequent operations
            have persistent audit trail. Base graph loading is blocking.
        """
        self.config: dict = config
        self.rel_schema = RelSchema()
        self.edge_weights: Dict[str, float] = self.rel_schema.REL_WEIGHTS
        self.default_sentiment: float = self.config["graph"]["senti_default"]

        self._graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self._node_features: Dict[str, NodeFeatures] = {}
        self._loaded_dates: Set[str] = set()

        # Setup logging with file handler for persistent logs
        # Path resolution accounts for nested module structure in deployment
        current_file: Path = Path(__file__).resolve()
        main_dir_path: Path = current_file.parent.parent.parent.parent

        tri_path: Path = main_dir_path / self.config["storage"]["tri_path"]

        logs_dir: Path = main_dir_path / self.config["storage"]["logs_dir"] / "dkg.log"
        self.logger: Logger = setup_logger(__name__, logs_dir)

        self._load_base_graph(tri_path)
        self.logger.info("Initialized DKG with %d base nodes", len(self._node_features))

    def _load_base_graph(self, triplets_path: Path) -> None:
        """
        Load static base triplets into graph structure.

        Processes newline-delimited JSON triplet file with graceful error
        handling to ensure partial loads do not corrupt graph state.

        Args:
            triplets_path: Path to JSONL file containing [head, tail, relation] triplets

        Note:
            Malformed lines are logged and skipped to maintain processing continuity.
            This design prioritizes availability over strict validation for batch loads.
        """
        if not triplets_path.exists():
            self.logger.warning("Base triplets file not found: %s", triplets_path)
            return

        num_edges = 0

        with open(triplets_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue

                try:
                    triplet: List[str] = json.loads(line)

                    if not isinstance(triplet, list) or len(triplet) != 3:
                        continue

                    head, tail, relation = triplet

                    self._add_edge(head, tail, relation)

                    num_edges += 1

                except json.JSONDecodeError as e:
                    # Log warning but continue processing to avoid single-point failures
                    self.logger.warning(
                        f"Warning: Skipping malformed JSON at {triplets_path}:{line_num} - {e}"
                    )

        self.logger.info("Loaded %d edges to base graph", num_edges)

    def _add_edge(self, head: str, tail: str, relation: str) -> None:
        """
        Add directed edge with relation label; create nodes if missing.

        Implements lazy node instantiation pattern: nodes are created with
        default sentiment values on first mention, avoiding pre-allocation
        overhead for sparse knowledge graphs.

        Args:
            head: Source entity identifier
            tail: Target entity identifier
            relation: Semantic relationship label from controlled vocabulary
        """
        for node_id in [head, tail]:
            if node_id not in self._node_features:
                self._node_features[node_id] = NodeFeatures(
                    entity_id=node_id,
                    historical_sentiment=self.default_sentiment,
                    current_sentiment=self.default_sentiment,
                )
        self._graph.add_edge(head, tail, relation=relation)

    def update_daily_triplets(self, date: str, triplets: List[List[str]]) -> None:
        """
        Incrementally add new triplets for a specific date.

        Maintains temporal isolation by tracking processed dates to prevent
        duplicate updates that could corrupt temporal state progression.

        Args:
            date: ISO format date string for temporal bookkeeping
            triplets: List of [head, tail, relation] triplets for this date

        Note:
            Duplicate date detection prevents accidental reprocessing but does
            not validate triplet content uniqueness within a date batch.
        """
        if date in self._loaded_dates:
            self.logger.debug("Skipping duplicate date processing: %s", date)
            return

        num_new_edges = 0
        for triplet in triplets:
            if len(triplet) != 3:
                continue
            head, tail, relation = triplet
            self._add_edge(head, tail, relation)
            num_new_edges += 1

        self._loaded_dates.add(date)
        self.logger.info("Updated DKG for %s: %d new edges added", date, num_new_edges)

    def update_sentiment_scores(
        self,
        entity_sentiments: Dict[str, Dict[str, float]],
        # name_to_id_map: Optional[Dict[str, str]] = None,
    ) -> None:
        """
        Update current_sentiment for entities mentioned in daily news.

        Applies lazy node creation for entities not present in base graph,
        enabling dynamic expansion as new entities appear in news streams.

        Args:
            entity_sentiments: Mapping of entity_id to sentiment score dictionary

        Note:
            Scores are clipped via NodeFeatures.update_current() to enforce
            value bounds. Missing entities receive default neutral sentiment.
        """
        updated_count = 0
        for entity_id, score in entity_sentiments.items():
            if entity_id not in self._node_features:
                self._node_features[entity_id] = NodeFeatures(
                    entity_id=entity_id,
                    historical_sentiment=self.default_sentiment,
                    current_sentiment=self.default_sentiment,
                )
            self._node_features[entity_id].update_current(score)
            updated_count += 1

        self.logger.info("Updated sentiment scores for %d entities", updated_count)

    def get_node_features(self, entity_ids: List[str]) -> Dict[str, float]:
        """
        Extract historical_sentiment for target entities (e.g., ETF holdings).

        Returns default sentiment for missing entities to maintain downstream
        pipeline continuity while logging discrepancies for audit purposes.

        Args:
            entity_ids: List of entity identifiers to query

        Returns:
            Dictionary mapping entity_id to rounded historical_sentiment value

        Note:
            Missing entity warnings help identify coverage gaps in knowledge
            graph construction without raising exceptions that halt processing.
        """
        missing_count = sum(1 for eid in entity_ids if eid not in self._node_features)

        result = {
            eid: (
                round(self._node_features[eid].historical_sentiment, 4)
                if eid in self._node_features
                else self.default_sentiment
            )
            for eid in entity_ids
        }

        if missing_count > 0:
            self.logger.warning(
                "%d entities not found in graph (%d total queried)", missing_count, len(entity_ids)
            )
        return result

    def get_graph_for_propagation(self) -> nx.MultiDiGraph:
        """
        Return graph object for propagation algorithms (read-only view).

        Note:
            Caller must treat returned graph as immutable to preserve
            temporal consistency guarantees. No copy is made for performance.
        """
        return self._graph

    def get_all_node_ids(self) -> List[str]:
        """
        Return list of all entity IDs currently in graph.

        Returns:
            List of entity identifiers in insertion order (not guaranteed sorted).
        """
        return list(self._node_features.keys())

    def promote_all_to_historical(self) -> None:
        """
        Commit propagated current_sentiment to historical state for all nodes.

        Implements temporal boundary advancement: after propagation algorithms
        compute new sentiment values, this method finalizes the timestep by
        promoting current values to historical state for next iteration.

        Note:
            Must be called exactly once per processing cycle. Multiple calls
            within same timestep will incorrectly advance temporal state.
        """
        for node in self._node_features.values():
            node.promote_to_historical()