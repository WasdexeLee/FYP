# =============================================================================
# Data Structures
# =============================================================================
"""
Core data structures for normalized entity extraction, knowledge base storage,
and relationship modeling.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


# Frozen to guarantee immutability and enable safe hashing for use in dictionaries or sets.
@dataclass(frozen=True)
class NormalizedEntity:
    """
    Immutable structure representing a normalized entity extracted from text.

    Attributes:
        text: The exact substring identified in the source text.
        label: The semantic category or type assigned to the entity.
        start_char: Zero-based index of the first character of the entity.
        end_char: Zero-based index of the character immediately following the entity.
        kb_id: Unique identifier in the knowledge base, if linked.
        kb_name: Preferred name of the entity in the knowledge base.
        kb_description: Brief description from the knowledge base.
        confidence: Probability score indicating extraction certainty.
        source: Origin of the entity, indicating whether it is knowledge base linked or unlinked.

    Note: This dataclass is intentionally frozen to prevent accidental modification after creation.
    """

    text: str
    label: str
    start_char: int
    end_char: int
    kb_id: Optional[str]
    kb_name: Optional[str]
    kb_description: Optional[str]
    confidence: float
    source: str


@dataclass
class KBEntity:
    """
    Mutable structure representing an entity stored in the knowledge base.

    Attributes:
        kb_id: Unique identifier for the entity.
        name: Primary label or canonical name.
        description: Detailed explanation of the entity.
        aliases: Alternative names or surface forms used to identify the entity.
        entity_type: Semantic category assigned to the entity.
        frequency: Base count or weight indicating entity prominence.
        vector: Optional dense representation for similarity calculations.

    Note: The vector field defaults to None and should be populated during embedding generation.
    """

    kb_id: str
    name: str
    description: str
    # Use default_factory to prevent shared mutable list instances across different objects.
    aliases: List[str] = field(default_factory=list)
    entity_type: str = ""
    frequency: int = 100
    vector: Optional[List[float]] = None


@dataclass
class RelEnhancedInput:
    """
    Input structure for relationship extraction models with enhanced context.

    Attributes:
        marked_text: Source text with entity boundaries explicitly annotated.
        ent_type_pair: Tuple containing the semantic types of the two target entities.
        ent_1_name: Canonical name of the first entity.
        ent_1_id: Knowledge base identifier for the first entity.
        ent_2_name: Canonical name of the second entity.
        ent_2_id: Knowledge base identifier for the second entity.
    """

    marked_text: str
    ent_type_pair: Tuple[str, str]
    ent_1_name: str
    ent_1_id: str
    ent_2_name: str
    ent_2_id: str


@dataclass
class RelOutput:
    """
    Output structure representing a predicted relationship between two entities.

    Attributes:
        ent_type_pair: Semantic types of the subject and object entities.
        ent_1_name: Canonical name of the first entity.
        ent_1_id: Knowledge base identifier for the first entity.
        ent_2_name: Canonical name of the second entity.
        ent_2_id: Knowledge base identifier for the second entity.
        label: Predicted relationship type connecting the two entities.
        confidence: Probability score indicating prediction certainty.
    """

    ent_type_pair: Tuple[str, str]
    ent_1_name: str
    ent_1_id: str
    ent_2_name: str
    ent_2_id: str
    label: str
    confidence: float