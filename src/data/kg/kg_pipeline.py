# =============================================================================
# KG-NER Pipeline: Main Entry Point
# =============================================================================
"""
Knowledge Graph NER Pipeline with CLI interface.

This module orchestrates Named Entity Recognition, Knowledge Base management,
and Relationship Extraction workflows. It provides a unified command-line
interface for batch processing, KB rebuilding, and model training operations.

Usage:
    python -m kg_pipeline.main --ner -c config/pipeline.yaml
    python -m kg_pipeline.main --kb-rebuild -c config/pipeline.yaml
"""

# =============================================================================
# Imports & Configuration
# =============================================================================

# Standard library imports grouped by functionality for maintainability.
import argparse
import logging
import sys
from pathlib import Path

# Third-party dependencies required for core functionality.
import spacy

# Inject project root into sys.path to support both script execution and
# package installation without modifying PYTHONPATH externally.
_project_root: Path = Path(__file__).resolve().parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.append(str(_project_root))

# Local module imports resolved after sys.path configuration.
from data.kg.ner import NERPipeline
from data.kg.kb_manager import KBManager
from data.kg.rel_extractor import RelExtractor

from utils.setup_utils import load_config, setup_logger


# =============================================================================
# Command-Line Interface Definition
# =============================================================================


def main() -> None:
    """
    Main entry point with CLI support for NER, KB, and Relation Extraction.

    Parses command-line arguments to determine execution mode, loads
    configuration, initializes logging, and dispatches to appropriate
    workflow handler.

    Returns:
        None

    Raises:
        SystemExit: On configuration load failure or unhandled exceptions.
    """
    parser = argparse.ArgumentParser(
        description="KG-NER Pipeline: NER, KB Management, and Relation Extraction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Examples:\n"
        "  %(prog)s --ner -c config/prod.yaml\n"
        "  %(prog)s --kb-rebuild -c config/dev.yaml",
    )

    # Enforce single workflow selection to prevent conflicting execution paths.
    mode_group = parser.add_mutually_exclusive_group(required=True)

    mode_group.add_argument(
        "--ner",
        action="store_true",
        help="Run NER and entity normalization on input text",
    )
    mode_group.add_argument(
        "--kb-rebuild",
        action="store_true",
        help="(Re)build Knowledge Base from Wikidata JSON",
    )
    mode_group.add_argument(
        "--rel-extract",
        action="store_true",
        help="Extract relationships using the configured model",
    )
    mode_group.add_argument(
        "--train-bert",
        action="store_true",
        help="Train/Fine-tune BERT model for relation extraction",
    )

    # Configuration path is required; short form improves CLI ergonomics.
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        required=True,
        metavar="PATH",
        help="Path to YAML configuration file relative to project root",
    )

    args = parser.parse_args()

    # Derive project root from file location to ensure consistent path resolution
    # across different invocation contexts (script, module, or installed package).
    current_file: Path = Path(__file__).resolve()
    main_dir_path: Path = current_file.parent.parent.parent.parent
    config_path: Path = main_dir_path / args.config

    # Load configuration early to fail fast on invalid settings before
    # initializing side-effect-heavy components like loggers.
    try:
        config: dict = load_config(config_path)
    except Exception as e:
        print(f"Error loading config from {config_path}: {e}", file=sys.stderr)
        sys.exit(1)

    # Configure logging with file and console outputs; settings are environment-aware
    # to support consistent observability across development and production.
    logs_dir: Path = main_dir_path / config["storage"]["logs_dir"]
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file: Path = logs_dir / "kg_pipeline.log"

    logger: logging.Logger = setup_logger(__name__, str(log_file))

    # Convert CLI flags to canonical mode strings for structured logging and
    # downstream monitoring; default fallback handles unexpected argument states.
    mode_str: str = next(
        (
            mode
            for flag, mode in [
                (args.ner, "NER"),
                (args.kb_rebuild, "KB-Rebuild"),
                (args.rel_extract, "Rel-Extract"),
                (args.train_bert, "Train-BERT"),
            ]
            if flag
        ),
        "Unknown",
    )

    logger.info(f"Starting pipeline in mode: {mode_str}")

    try:
        # Route execution to the selected workflow; each handler encapsulates
        # its own error handling and logging context for isolation.
        if args.kb_rebuild:
            _run_kb_rebuild(config["ner_param"]["model_name"], config_path, logger)
        elif args.ner:
            _run_ner_pipeline(config_path, logger)
        elif args.rel_extract:
            _run_rel_extraction(config_path, logger)
        elif args.train_bert:
            _run_bert_training(config_path, logger)

    except Exception as e:
        # Capture full stack trace for post-mortem debugging while maintaining
        # expected exit behavior for orchestration tools.
        logger.exception(f"Pipeline failed unexpectedly: {e}")
        raise


# =============================================================================
# Workflow Handler Functions
# =============================================================================


def _run_kb_rebuild(model_name: str, config_path: Path, logger: logging.Logger) -> None:
    """
    Execute Knowledge Base rebuild workflow.

    Initializes spaCy model and KBManager, then triggers full KB
    reconstruction from configured Wikidata source.

    Args:
        model_name: spaCy model identifier to load for NER processing.
        config_path: Absolute path to YAML configuration file.
        logger: Pre-configured logger instance for structured output.

    Returns:
        None

    Note:
        This operation is I/O intensive and may take significant time
        depending on Wikidata source size.
    """
    logger.info("Mode: KB Rebuild")

    try:
        nlp: spacy.Language = spacy.load(model_name)
        kb_manager: KBManager = KBManager(nlp, str(config_path))
        kb_manager.build_kb()
        logger.info("KB rebuild completed successfully")
    except Exception as e:
        logger.exception(f"KB rebuild failed: {e}")
        raise


def _run_ner_pipeline(config_path: Path, logger: logging.Logger) -> None:
    """
    Execute NER and entity normalization workflow with batch processing.

    Reads input texts from configured source, processes in batches to
    manage memory usage, normalizes entities against KB, and writes
    filtered results to JSONL output.

    Args:
        config_path: Absolute path to YAML configuration file.
        logger: Pre-configured logger instance for structured output.

    Returns:
        None

    Note:
        Only records with >1 distinct normalized entity are written to
        output to reduce noise in downstream processing.
    """
    logger.info("Mode: NER Processing")

    # Pipeline initialization loads model weights and hyperparameters from config;
    # batch processing is handled internally to balance throughput and memory.
    try:
        pipeline: NERPipeline = NERPipeline(config_path=str(config_path))
        pipeline.run_pipeline()
        logger.info("Named Entity Recognition completed successfully")
    except Exception as e:
        logger.exception(f"Named Entity Recognition failed: {e}")
        raise


def _run_rel_extraction(config_path: Path, logger: logging.Logger) -> None:
    """
    Execute Relationship Extraction workflow.

    Args:
        config_path: Absolute path to YAML configuration file.
        logger: Pre-configured logger instance for structured output.

    Returns:
        None
    """
    logger.info("Mode: Relationship Extraction")

    try:
        rel_extractor: RelExtractor = RelExtractor(str(config_path))
        rel_extractor.extract_relationships()
        logger.info("Relationship extraction completed successfully")
    except Exception as e:
        logger.exception(f"Relationship extraction failed: {e}")
        raise


def _run_bert_training(config_path: Path, logger: logging.Logger) -> None:
    """
    Execute BERT Training workflow for relation extraction model.

    Args:
        config_path: Absolute path to YAML configuration file.
        logger: Pre-configured logger instance for structured output.

    Returns:
        None

    Note:
        Training progress and metrics logged at INFO level; errors
        logged at EXCEPTION level with full traceback.
    """
    logger.info("Mode: BERT Training")

    try:
        rel_extractor: RelExtractor = RelExtractor(str(config_path))
        rel_extractor.train_bert()
        logger.info("BERT training completed successfully")
    except Exception as e:
        logger.exception(f"BERT training failed: {e}")
        raise


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == "__main__":
    main()