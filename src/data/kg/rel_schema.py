# =============================================================================
# Financial Network Relationship Schema and Validation
# =============================================================================

"""
Defines entity relationship schemas, impact weights, and validation logic for
financial and organizational knowledge graphs. Provides centralized mappings
between entity type pairs and allowed relationships, along with quantitative
weights for graph traversal and risk propagation analysis.
"""

# =============================================================================
# Imports & Configuration
# =============================================================================

from typing import Dict, Tuple, List, Set, Optional


class RelSchema:
    """
    Manages relationship schemas, weight tiers, and validation methods for entity pairs.

    Provides centralized definitions for allowed relationships between entity types,
    numerical weights indicating relationship impact, and utility methods for
    bidirectional mapping and structural validation.
    """

    def __init__(self) -> None:
        """
        Initialize relationship mappings, weight tiers, and lookup dictionaries.

        Populates the schema with predefined entity-type relationship matrices,
        assigns impact weights based on structural and financial significance,
        and prepares lazy-initialization structures for identifier mapping.
        """
        # Defer dictionary construction until first lookup to reduce initialization overhead.
        self.rel_to_id_dict: Optional[Dict[str, int]] = None
        self.id_to_rel_dict: Optional[Dict[int, str]] = None

        # Store permitted relationship types for each entity pair combination to enforce structural validation.
        self.RELATIONSHIPS: Dict[Tuple[str, str], List[str]] = {
            # Captures hierarchical, financial, and operational dependencies to enable
            # accurate risk propagation and market impact analysis.
            ("ORG", "ORG"): [
                "SUBSIDIARY_OF",
                "PARENT_OF",
                "ACQUIRED_BY",
                "ACQUIRED",
                "MERGED_WITH",
                "INVESTOR_IN",
                "SUPPLIER_TO",
                "CUSTOMER_OF",
                "BUSINESS_PARTNER_WITH",
                "COMPETITOR_OF",
                "ANALYST_COVERING",
                "REGULATES",
                "REPORTS_TO",
            ],
            # Links organizations to intellectual property or commercial offerings for
            # revenue generation tracking and brand sentiment analysis.
            ("ORG", "PRODUCT"): [
                "OWNS",
                "BUSINESS_PARTNER_WITH",
            ],
            # Maps organizational presence to geographic regions to monitor exposure
            # and regulatory compliance requirements.
            ("ORG", "GPE"): [
                "HEADQUARTERED_IN",
                "OPERATES_IN",
                "MANUFACTURES_IN",
                "DERIVES_REVENUE_FROM",
                "ANALYST_COVERING",
                "REPORTS_TO",
            ],
            # Captures influence, endorsement, and competitive dynamics between
            # organizations and key individuals.
            ("ORG", "PERSON"): [
                "ENDORSES",
                "COMPETITOR_OF",
                "BUSINESS_PARTNER_WITH",
                "ACQUIRED_BY",
                "OWNS",
            ],
            # Models direct interpersonal connections to assess insider risk or
            # network influence pathways.
            ("PERSON", "PERSON"): [
                "SPOUSE_OF",
                "BUSINESS_PARTNER_WITH",
                "REPORTS_TO",
                "PREVIOUSLY_WORKED_WITH",
                "COMPETITOR_OF",
            ],
            # Tracks individual advocacy or commercial adoption to measure product
            # sentiment and market reach.
            ("PERSON", "PRODUCT"): [
                "ENDORSES",
                "USES",
            ],
            # Defines employment, governance, and strategic roles to drive sentiment
            # and control propagation through the network.
            ("PERSON", "ORG"): [
                "CEO_OF",
                "EXECUTIVE_OF",
                "BOARD_MEMBER_OF",
                "EMPLOYEE_OF",
                "FOUNDER_OF",
                "INVESTOR_IN",
                "ANALYST_COVERING",
                "ADVISOR_TO",
                "MEMBER_OF",
                "COMPETITOR_OF",
                "ENDORSES",
                "BUSINESS_PARTNER_WITH",
                "PREVIOUSLY_WORKED_WITH",
                "REPORTS_TO",
                "USES",
                "CUSTOMER_OF",
            ],
            # Associates individuals with geographic regions for political, regulatory,
            # and affiliation analysis.
            ("PERSON", "GPE"): [
                "REPRESENTS",
                "ELECTED_FROM",
                "RESIDES_IN",
                "ANALYST_COVERING",
                "BORN_IN",
                "NATIONAL_OF",
                "OPERATES_IN",
                "EMPLOYEE_OF",
                "COMPETITOR_OF",
            ],
            # Records commercial partnerships from the product perspective to identify
            # distribution or licensing networks.
            ("PRODUCT", "ORG"): [
                "BUSINESS_PARTNER_WITH",
            ],
            # Maps products to regions for market access and regulatory compliance
            # tracking.
            ("PRODUCT", "GPE"): [
                "BUSINESS_PARTNER_WITH",
            ],
            # Establishes jurisdictional oversight and public procurement ties to
            # evaluate state-level financial exposure.
            ("GPE", "ORG"): [
                "REGULATES",
                "CUSTOMER_OF",
            ],
            # Defines governmental authority over individuals or public consumer
            # relationships for compliance monitoring.
            ("GPE", "PERSON"): [
                "REGULATES",
                "CUSTOMER_OF",
                "COMPETITOR_OF",
            ],
            # Models regional or national market competition and geopolitical
            # alignment patterns.
            ("GPE", "GPE"): [
                "COMPETITOR_OF",
            ],
            # Records state-level commercial agreements or procurement contracts for
            # supply chain dependency analysis.
            ("GPE", "PRODUCT"): [
                "BUSINESS_PARTNER_WITH",
            ],
        }

        # Assign numerical impact scores to quantify risk propagation strength across
        # the graph.
        self.REL_WEIGHTS: Dict[str, float] = {
            # Represents critical structural changes or single-point failures that
            # trigger immediate and severe risk propagation.
            "ACQUIRED": 0.95,
            "ACQUIRED_BY": 0.95,
            "CEO_OF": 0.95,
            "FOUNDER_OF": 0.95,
            "MERGED_WITH": 0.95,
            "PARENT_OF": 0.95,
            "SUBSIDIARY_OF": 0.95,
            # Captures high-level governance, regulatory, or financial exposure that
            # significantly influences organizational stability.
            "BOARD_MEMBER_OF": 0.90,
            "EXECUTIVE_OF": 0.90,
            "REGULATES": 0.90,
            "DERIVES_REVENUE_FROM": 0.85,
            "HEADQUARTERED_IN": 0.85,
            "INVESTOR_IN": 0.85,
            "REPRESENTS": 0.85,
            "ELECTED_FROM": 0.85,
            # Denotes strategic dependencies, asset control, or advisory influence
            # contributing to medium-high operational risk.
            "BUSINESS_PARTNER_WITH": 0.80,
            "MANUFACTURES_IN": 0.80,
            "OPERATES_IN": 0.80,
            "OWNS": 0.80,
            "ADVISOR_TO": 0.75,
            "MEMBER_OF": 0.75,
            # Reflects general commercial ties, affiliations, or public sentiment that
            # provide context but carry moderate propagation impact.
            "CUSTOMER_OF": 0.70,
            "SUPPLIER_TO": 0.70,
            "ENDORSES": 0.65,
            "EMPLOYEE_OF": 0.65,
            "RESIDES_IN": 0.65,
            "ANALYST_COVERING": 0.60,
            "COMPETITOR_OF": -0.60,
            "NATIONAL_OF": 0.60,
            # Indicates historical, personal, or low-commitment connections serving as
            # background context with minimal direct risk impact.
            "REPORTS_TO": 0.50,
            "SPOUSE_OF": 0.50,
            "USES": 0.40,
            "BORN_IN": 0.30,
            "PREVIOUSLY_WORKED_WITH": 0.30,
            # Provides a neutral baseline for unknown or unclassified relationships.
            "NO_RELATION": 0.00,
        }

        # Precompute dictionary keys to accelerate validation checks during graph
        # traversal operations.
        self.rel_keys: List[Tuple[str, str]] = list(self.RELATIONSHIPS.keys())

    @property
    def relationships(self) -> List[str]:
        """
        Return a sorted list of all unique relationship types in the schema.

        Aggregates relationships from all entity type pairs and appends the default
        fallback type to ensure comprehensive graph coverage.
        
        Returns:
            List of unique relationship strings, sorted alphabetically.
        """
        all_relationships: Set[str] = set()

        for rel_list in self.RELATIONSHIPS.values():
            all_relationships.update(rel_list)

        all_relationships.add("NO_RELATION")

        return sorted(list(all_relationships))

    def rel2id(self, rel: str) -> int:
        """
        Convert a relationship string to its corresponding integer identifier.

        Args:
            rel: The relationship string to convert.
        
        Returns:
            Integer identifier for the relationship. Returns the identifier for
            NO_RELATION if the input is unrecognized.
        
        Note: Dictionary is initialized lazily on first access to defer computation
        until the full relationship list is resolved.
        """
        if not self.rel_to_id_dict:
            self.rel_to_id_dict = {rel: i for i, rel in enumerate(self.relationships)}

        return self.rel_to_id_dict.get(rel, self.rel_to_id_dict.get("NO_RELATION", 0))

    def id2rel(self, rel_id: int) -> str:
        """
        Convert an integer identifier back to its relationship string.

        Args:
            rel_id: The integer identifier to convert.
        
        Returns:
            Relationship string corresponding to the identifier. Returns NO_RELATION
            if the identifier is unrecognized.
        """
        if not self.id_to_rel_dict:
            self.id_to_rel_dict = {i: rel for i, rel in enumerate(self.relationships)}

        return self.id_to_rel_dict.get(rel_id, "NO_RELATION")

    def val_pair(self, pair: Tuple[str, str]) -> bool:
        """
        Validate whether an entity type pair is defined in the schema.

        Args:
            pair: A tuple containing source and target entity type strings.
        
        Returns:
            True if the pair exists in the relationship matrix, False otherwise.
        """
        return pair in self.rel_keys

    def val_rel(self, type_pair: Tuple[str, str], relationship: str) -> bool:
        """
        Validate whether a specific relationship is permitted for a given entity pair.

        Args:
            type_pair: A tuple of source and target entity types.
            relationship: The relationship string to validate.
        
        Returns:
            True if the relationship is allowed for the entity pair, False otherwise.
        """
        return relationship in self.RELATIONSHIPS.get(type_pair, [])

    def get_weight(self, relationship: str) -> float:
        """
        Retrieve the impact weight assigned to a relationship.

        Args:
            relationship: The relationship string to look up.
        
        Returns:
            Float weight between 0.0 and 1.0. Returns 0.0 if the relationship
            is not found in the weight dictionary.
        """
        return self.REL_WEIGHTS.get(relationship, 0.0)