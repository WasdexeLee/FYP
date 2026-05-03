# =============================================================================
# Entity Sentiment Data Structures
# =============================================================================
"""
Defines data structures for representing and aggregating sentiment scores for named entities extracted from textual documents.
"""

from dataclasses import dataclass
from typing import Optional, Dict, Any

import numpy as np


@dataclass
class EntitySentiment:
    """
    Represents the sentiment analysis output for a single identified entity.

    Provides a standardized container for polarity and contextual relevance
    metrics that can be aggregated across multiple sources.

    Attributes:
        entity_name: The normalized string representation of the entity.
        sentiment_score: The polarity score indicating positive or negative sentiment.
        contextual_weight: The relevance factor used to scale the score during aggregation.
        source_doc_id: Optional identifier for the originating document.

    Note: Score and weight values are automatically clipped to valid ranges during
    initialization to prevent downstream calculation errors from malformed inputs.
    """

    entity_name: str
    sentiment_score: float
    contextual_weight: float
    source_doc_id: Optional[str] = None

    # Ensure numerical stability by restricting values to expected operational bounds.
    def __post_init__(self):
        self.sentiment_score = np.clip(self.sentiment_score, -1.0, 1.0)
        self.contextual_weight = np.clip(self.contextual_weight, 0.0, 1.0)


@dataclass
class AggregatedEntitySentiment:
    """
    Represents the consolidated sentiment metric for an entity across multiple sources.

    Stores the final computed score and the cumulative weight used to derive it,
    enabling traceability and further mathematical operations.

    Attributes:
        entity_name: The normalized string representation of the entity.
        final_score: The weighted average sentiment across all processed documents.
        total_weight: The sum of contextual weights used in the aggregation.
    """

    entity_name: str
    final_score: float
    total_weight: float

    def to_dict(self) -> Dict[str, Any]:
        """
        Converts the aggregated sentiment object into a serializable dictionary format.

        Returns:
            Dictionary containing the rounded final score and total weight for
            external storage or transmission.
        """
        return {
            "score": round(self.final_score, 4),
            "weight": round(self.total_weight, 4),
        }