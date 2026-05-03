"""
Relation-aware sentiment propagation via weighted message passing.

This module implements an iterative algorithm that distributes sentiment signals
across a knowledge graph based on relation-specific edge weights and polarity rules.
"""

# =============================================================================
# Imports & Configuration
# =============================================================================

import sys
from pathlib import Path
from typing import Dict

import networkx as nx
import numpy as np

_project_root: Path = Path(__file__).resolve().parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.append(str(_project_root))

from data.propagation.dkg import DynamicKGGraph, NodeFeatures
from data.kg.rel_schema import RelSchema


# =============================================================================
# Core Implementation
# =============================================================================

class HybridMessagePassing:
    """
    Relation-aware sentiment propagation using weighted message passing.

    This class aggregates neighbor sentiment signals through configurable relation weights,
    inverting polarity for competitive relationships and normalizing outputs when requested.

    Args:
        config: Configuration dictionary containing graph bounds, propagation parameters, and normalization settings.

    Note: Edge weights and sentiment bounds are extracted directly from the provided configuration.
    """

    def __init__(self, config: Dict) -> None:
        """
        Initialize the propagation engine with graph bounds and relation weights.

        Args:
            config: Nested configuration dictionary specifying graph parameters and propagation settings.
        """
        self.config = config

        senti_min: float = config["graph"]["senti_min"]
        senti_max: float = config["graph"]["senti_max"]
        self.senti_bounds: tuple[float, float] = (senti_min, senti_max)
        self.senti_default: float = config["graph"]["senti_default"]

        self.num_rounds: int = config["propagation"]["hybrid"]["num_rounds"]
        self.normalize_output: bool = config["propagation"]["hybrid"]["normalize_output"]

        self.rel_schema = RelSchema()
        self.edge_weights: Dict[str, float] = self.rel_schema.REL_WEIGHTS

    def propagate(self, graph: DynamicKGGraph, **kwargs) -> Dict[str, float]:
        """
        Execute hybrid message passing to propagate sentiment scores across the graph.

        Args:
            graph: Knowledge graph instance containing node features and adjacency structure.
            **kwargs: Additional propagation parameters (reserved for future extension).

        Returns:
            Mapping of node identifiers to clipped sentiment scores within configured bounds.
        """

        nx_graph = graph.get_graph_for_propagation()
        node_features = graph._node_features

        raw_scores = self._run_propagation(nx_graph, node_features)

        return {nid: self.clip_sentiment(score) for nid, score in raw_scores.items()}

    def clip_sentiment(self, value: int | float) -> float:
        """
        Restrict sentiment values to configured bounds while handling invalid numerical inputs.

        Args:
            value: Raw numerical sentiment score to evaluate.

        Returns:
            Clipped sentiment score as a floating-point number, or default value if input is invalid.
        """
        # Default to configured fallback when input type is unsupported
        if not isinstance(value, (int, float)):
            return self.senti_default

        # Handle NaN values explicitly since they fail standard comparison operators
        if value != value:
            return self.senti_default

        return max(self.senti_bounds[0], min(self.senti_bounds[1], float(value)))

    def _run_propagation(
        self,
        graph: nx.MultiDiGraph,
        node_features: Dict[str, NodeFeatures],
    ) -> Dict[str, float]:
        """
        Perform iterative message passing with relation-aware weighting and aggregation.

        Args:
            graph: NetworkX multi-directed graph representing the knowledge graph topology.
            node_features: Mapping of node identifiers to their initial feature states.

        Returns:
            Mapping of node identifiers to aggregated sentiment scores after specified rounds.
        """
        node_ids = list(node_features.keys())

        # Initialize message state using existing sentiment values to preserve prior context
        messages = {nid: node.current_sentiment for nid, node in node_features.items()}

        for _ in range(self.num_rounds):
            new_messages = messages.copy()

            for target in node_ids:
                agg = 0.0
                weight_sum = 0.0

                # Iterate over incoming edges to aggregate inbound sentiment signals
                for source, _, data in graph.in_edges(target, keys=False, data=True):
                    relation = data.get("relation", "default")
                    # Resolve relation-specific weight, falling back to default for unknown relations
                    weight = self.edge_weights.get(relation, self.edge_weights.get("default", 0.5))

                    # Accumulate weighted sentiment, treating missing source messages as neutral
                    agg += weight * messages.get(source, 0.0)
                    # Track absolute weight magnitude to normalize contributions regardless of polarity
                    weight_sum += abs(weight)

                # Prevent division by zero when a node has no incoming weighted edges
                if weight_sum > 0:
                    # Compute normalized weighted average for the target node
                    new_messages[target] = agg / weight_sum

            messages = new_messages

        # Apply L2 normalization to scale output vectors when configured
        if self.normalize_output:
            # Calculate vector magnitude, defaulting to one to avoid division by zero
            norm = np.sqrt(sum(v**2 for v in messages.values())) or 1.0
            messages = {k: v / norm for k, v in messages.items()}

        return messages