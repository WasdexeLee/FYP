# =============================================================================
# PERSONALIZED PAGERANK PROPAGATION
# =============================================================================
"""Sentiment propagation via Personalized PageRank."""

import sys
from pathlib import Path
from typing import Dict, List
from logging import Logger

import networkx as nx
import numpy as np

# Ensure project root is accessible for local package imports during execution
_project_root: Path = Path(__file__).resolve().parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.append(str(_project_root))

from data.propagation.dkg import DynamicKGGraph, NodeFeatures
from utils.setup_utils import setup_logger

class PersonalizedPageRank:
    """Perform sentiment diffusion across a knowledge graph using Personalized PageRank.

    The algorithm concentrates teleport probability on news-mentioned entities,
    balances random walks with damping factors, and outputs steady-state visit
    probabilities weighted by source sentiment.

    Args:
        config: Configuration dictionary containing sentiment bounds, propagation parameters, and storage paths.

    Note:
        Ensure source nodes contain valid sentiment values before execution to prevent scaling artifacts.
    """

    def __init__(self, config: Dict) -> None:
        """Initialize the propagation algorithm with configuration parameters and logging.

        Args:
            config: Nested dictionary containing sentiment bounds, page rank settings, and log paths.
        """
        self.config = config

        # Extract sentiment bounds to enforce valid output ranges during propagation
        senti_min: float = config["graph"]["senti_min"]
        senti_max: float = config["graph"]["senti_max"]
        self.senti_bounds: tuple[float, float] = (senti_min, senti_max)
        self.senti_default: float = config["graph"]["senti_default"]

        # Extract convergence parameters to balance accuracy and computation time
        self.damping: float = config["propagation"]["page_rank"]["damping"]
        self.max_iter: int = config["propagation"]["page_rank"]["max_iter"]
        self.tol: float = float(config["propagation"]["page_rank"]["tol"])

        # Configure persistent logging to track algorithm execution and convergence behavior
        current_file: Path = Path(__file__).resolve()
        main_dir_path: Path = current_file.parent.parent.parent.parent

        logs_dir: Path = main_dir_path / self.config["storage"]["logs_dir"] / "algo_page_rank.log"
        self.logger: Logger = setup_logger(__name__, logs_dir)

    def propagate(
        self, graph: DynamicKGGraph, source_nodes: List[str]
    ) -> Dict[str, float]:
        """Execute the sentiment propagation pipeline and return final scores.

        Args:
            graph: Dynamic knowledge graph instance containing nodes and edges.
            source_nodes: List of entity identifiers to use as teleportation sources.

        Returns:
            Dictionary mapping node identifiers to their final clipped sentiment scores.

        Note:
            Post-processing step is currently disabled pending integration.
        """

        nx_graph = graph.get_graph_for_propagation()
        node_features = graph._node_features

        raw_scores = self._run_propagation(nx_graph, node_features, source_nodes)
        # TODO: Re-enable post-processing once normalization logic is finalized
        # return postprocess_scores(raw_scores, self.config)

        return {nid: self.clip_sentiment(score) for nid, score in raw_scores.items()}

    def clip_sentiment(self, value: int | float) -> float:
        """Restrict sentiment values to predefined bounds and handle invalid inputs.

        Args:
            value: Raw sentiment score to validate and clip.

        Returns:
            Clipped sentiment value within configured bounds, or default value for invalid inputs.
        """
        # Return default value to prevent propagation of non-numeric types
        if not isinstance(value, (int, float)):
            return self.senti_default

        # Return default value to maintain numerical stability during aggregation
        if value != value:  # Detect NaN values
            return self.senti_default

        return max(self.senti_bounds[0], min(self.senti_bounds[1], float(value)))

    def _run_propagation(
        self,
        graph: nx.MultiDiGraph,
        node_features: Dict[str, NodeFeatures],
        source_nodes: List[str],

    ) -> Dict[str, float]:
        """Execute Personalized PageRank with a sentiment-weighted teleport vector.

        Args:
            graph: NetworkX graph representation for algorithm execution.
            node_features: Dictionary mapping node identifiers to their current feature sets.
            source_nodes: List of node identifiers to initialize the teleport vector.

        Returns:
            Dictionary mapping node identifiers to scaled propagation scores.

        Note:
            Falls back to damped personalization baseline if convergence fails.
        """
        if not source_nodes:
            return {nid: 0.0 for nid in node_features}

        # Initialize teleport vector to distribute source sentiment across the graph
        teleport = np.zeros(len(node_features))
        node_list = list(node_features.keys())
        node_index = {nid: i for i, nid in enumerate(node_list)}

        for nid in source_nodes:
            if nid in node_index:
                idx = node_index[nid]
                teleport[idx] = node_features[nid].current_sentiment

        # Normalize vector to ensure valid probability distribution for teleportation
        if teleport.sum() != 0:
            teleport = teleport / np.abs(teleport).sum()

        personalization = {node_list[i]: teleport[i] for i in range(len(node_list))}

        try:
            scores = nx.pagerank(
                graph,
                alpha=self.damping,
                personalization=personalization,
                max_iter=self.max_iter,
                tol=self.tol,
                weight=None,
            )
            converged = True
        except nx.PowerIterationFailedConvergence as e:
            # Log convergence failure and continue execution with fallback strategy
            self.logger.warning(
                f"PPR failed to converge after {self.max_iter} iterations: {e}. "
                f"Falling back to damped personalization baseline."
            )
            # Apply zero-order approximation to maintain baseline signal when iteration fails
            scores = {nid: (1 - self.damping) * teleport[i] for i, nid in enumerate(node_list)}
            converged = False

        # Scale scores to maintain relative sentiment magnitude across different source intensities
        max_source = max(
            (abs(float(node_features[nid].current_sentiment)) for nid in source_nodes if nid in node_features),
            default=1.0,
        )

        scaled_scores = {nid: score * max_source for nid, score in scores.items()}
        
        # Log fallback activation to assist with debugging and performance monitoring
        if not converged:
            self.logger.debug(f"Returned {sum(1 for v in scaled_scores.values() if v != 0.0)} non-zero fallback scores.")
            
        return scaled_scores