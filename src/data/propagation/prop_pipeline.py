# =============================================================================
# KG Sentiment Propagation Pipeline
# =============================================================================
"""
Daily sentiment propagation through financial knowledge graph.

This module orchestrates the injection of news-derived sentiment scores into
a dynamic knowledge graph, propagates influence via configurable algorithms,
and extracts updated scores for target ETF holdings. Designed for temporal
isolation to prevent look-ahead bias in financial analysis.
"""

# =============================================================================
# Imports & Configuration
# =============================================================================

# Standard library imports
import argparse, logging, sys, json
from pathlib import Path
from typing import Dict, List

# Inject project root into sys.path to enable local module imports in development environments.
_project_root: Path = Path(__file__).resolve().parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.append(str(_project_root))

# Local modules
from data.propagation.dkg import DynamicKGGraph
from data.propagation.algo_page_rank import PersonalizedPageRank
from data.propagation.algo_message_pass import HybridMessagePassing
from utils.setup_utils import load_config, setup_logger


# =============================================================================
# Command-Line Interface Definition
# =============================================================================


def main() -> None:
    """
    Main entry point for KG sentiment propagation pipeline.

    Orchestrates daily graph updates, sentiment injection, propagation,
    and output generation with strict temporal isolation.

    Returns:
        None

    Raises:
        SystemExit: On configuration or I/O errors
    """
    parser = argparse.ArgumentParser(
        description="KG Sentiment Propagation: Diffuse news sentiment through financial knowledge graph",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Examples:\n"
        "  %(prog)s --config config/propagation.yaml --method page_rank\n"
        "  %(prog)s --config config/propagation.yaml --method hybrid --start-date 2020-01-01",
    )

    parser.add_argument(
        "-c",
        "--config",
        type=str,
        required=True,
        metavar="PATH",
        help="Path to YAML configuration file",
    )

    args = parser.parse_args()

    current_file: Path = Path(__file__).resolve()
    main_dir_path: Path = current_file.parent.parent.parent.parent

    config_path: Path = main_dir_path / args.config

    # Load configuration with error handling for graceful failure on invalid config.
    try:
        config: Dict = load_config(config_path)
    except Exception as e:
        print(f"Error loading config: {e}", file=sys.stderr)
        sys.exit(1)

    # Setup logging to configured directory for pipeline observability.
    logs_dir: Path = main_dir_path / config["storage"]["logs_dir"]
    logger: logging.Logger = setup_logger(__name__, str(logs_dir / "prop_pipeline.log"))

    logger.info(f"Starting propagation pipeline | method={config['propagation']['method']}")

    try:
        _run_propagation_pipeline(config, logger)
        logger.info("Pipeline completed successfully")
    except Exception as e:
        logger.exception(f"Pipeline failed: {e}")
        sys.exit(1)


# =============================================================================
# Pipeline Orchestrator
# =============================================================================


def _run_propagation_pipeline(config: Dict, logger: logging.Logger) -> None:
    """
    Execute end-to-end daily propagation workflow.

    Workflow:
    1. Initialize DynamicKGGraph with base triplets
    2. Load target holdings set for extraction
    3. Iterate dates in chronological order:
       a. Update graph with daily triplets
       b. Inject daily sentiment scores
       c. Run propagation algorithm
       d. Update historical_sentiment state
       e. Extract scores for holdings and write output
    4. Persist output as JSONL

    Args:
        config: Loaded YAML configuration dictionary
        logger: Pre-configured logger instance

    Returns:
        None

    Note:
        Strict chronological processing ensures no look-ahead bias.
        Each day's historical_sentiment depends only on data ≤ that date.
    """

    current_file: Path = Path(__file__).resolve()
    main_dir_path: Path = current_file.parent.parent.parent.parent

    holdings_path: Path = main_dir_path / config["storage"]["holdings_path"]
    tri_infer_path: Path = main_dir_path / config["storage"]["tri_infer_path"]
    prop_senti_path: Path = main_dir_path / config["storage"]["prop_senti_path"]

    # Initialize graph with configuration for dynamic triplet management.
    logger.info("Initializing knowledge graph...")
    graph = DynamicKGGraph(
        config=config
    )
    logger.info(f"Graph initialized with {len(graph.get_all_node_ids())} nodes")

    # Load and deduplicate ETF holdings from JSONL into set.
    target_holdings: List[str] = []

    with open(holdings_path, "r", encoding="utf-8") as f:
        try:
            target_holdings = json.loads(f.readline())
        except json.JSONDecodeError as e:
            logger.warning(f"Warning: Failed to parse JSON at {holdings_path} - {e}")

    logger.info(f"Target holdings list size: {len(target_holdings)}")

    # Initialize propagation algorithm based on configured method.
    method = config["propagation"]["method"]
    if method == "page_rank":
        output_path: Path = main_dir_path / config["storage"]["output_page_rank_path"]
        propagator = PersonalizedPageRank(config)
    elif method == "hybrid":
        output_path: Path = main_dir_path / config["storage"]["output_hybrid_path"]
        propagator = HybridMessagePassing(config)
    logger.info(f"Loaded propagation method: {method}")


    dates: List[str] = []
    tri_infer: dict = {}
    prop_senti: dict = {}

    # Load daily triplet inference data with resilient parsing for malformed entries.
    with open(tri_infer_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                date = record.get("date")
                rel = record.get("rel")

                tri_infer[date] = rel
            except json.JSONDecodeError as e:
                # Log warning but continue processing to maintain pipeline robustness.
                logger.warning(
                    f"Warning: Skipping malformed JSON at {tri_infer_path}:{line_num} - {e}"
                )

    # Load daily sentiment scores with resilient parsing for malformed entries.
    with open(prop_senti_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                date = record.get("date")
                ent = record.get("entity_sentiments")

                dates.append(date)
                prop_senti[date] = ent
            except json.JSONDecodeError as e:
                # Log warning but continue processing to maintain pipeline robustness.
                logger.warning(
                    f"Warning: Skipping malformed JSON at {prop_senti_path}:{line_num} - {e}"
                )

    # Process each date chronologically to maintain temporal isolation.
    for date in dates:

        # Update graph structure with daily inferred triplets.
        if date in tri_infer:
            graph.update_daily_triplets(date, tri_infer[date])

        # Inject daily sentiment scores into node features.
        graph.update_sentiment_scores(prop_senti[date])

        # Identify source nodes with meaningful sentiment signal for propagation seeding.
        source_nodes = [
            nid for nid, nf in graph._node_features.items() if abs(nf.current_sentiment) > 1e-6
        ]

        # Run propagation algorithm if source nodes contain sentiment signal.
        if source_nodes:
            propagated_scores = propagator.propagate(
                graph,
                source_nodes=source_nodes,
            )
            # Update current_sentiment with propagated values for nodes in graph.
            for nid, score in propagated_scores.items():
                if nid in graph._node_features:
                    graph._node_features[nid].update_current(score)

        # Promote current sentiment to historical state to prevent look-ahead in subsequent iterations.
        graph.promote_all_to_historical()

        # Extract sentiment scores for target holdings for output generation.
        extracted_scores = graph.get_node_features(target_holdings)

        # Write output record to append-only JSONL file for downstream consumption.
        output_record = {
            "date": date,
            "senti_score": extracted_scores,
        }

        with open(output_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(output_record, ensure_ascii=False) + "\n")


    logger.info(f"Output written to {output_path}")


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == "__main__":
    main()