# =============================================================================
# Imports & Configuration
# =============================================================================

# Standard library imports for JSON handling, regex, system operations, and path management
import json
import re
import sys
from pathlib import Path
from typing import List

# Third-party imports for progress tracking, parallel execution, and LLM inference
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
from llama_cpp import Llama, LlamaGrammar

# Local module imports
# Resolve project root dynamically to support flexible deployment structures
_project_root: Path = Path(__file__).resolve().parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.append(str(_project_root))

from data.sentiment.models import EntitySentiment
from utils.setup_utils import load_config, setup_logger


# =============================================================================
# SentimentLLM Class Definition
# =============================================================================


class SentimentLLM:
    """LLaMA-CPP-Python wrapper for entity-level sentiment extraction.

    This class provides a unified interface for loading quantized GGUF models
    from HuggingFace Hub and generating structured sentiment predictions with
    grammar-constrained JSON output.

    Key capabilities:
    - Q4_K_M quantization support for efficient memory usage on consumer hardware
    - Hybrid CPU/GPU offloading optimized for systems with 4GB VRAM constraints
    - Grammar-constrained generation ensuring valid, parseable JSON output
    - Consistent public API: generate_sentiment_batch(texts) -> List[EntitySentiment]

    Args:
        config_path: Path to YAML/JSON configuration file containing model settings

    Note: Model loading leverages HuggingFace Hub cache management for safe,
          repeatable downloads without redundant network requests.
    """

    def __init__(self, config_path: Path):
        """Initialize the SentimentLLM instance with configuration-driven settings.

        Configures model loading parameters, logging infrastructure, grammar
        constraints, and generation hyperparameters based on the provided config file.

        Args:
            config_path: Path to the configuration file containing model parameters

        Note: GPU offloading strategy prioritizes performance within strict VRAM
              constraints; use_mlock=False allows OS swap to prevent out-of-memory errors.
        """
        self.config = load_config(config_path)
        model_cfg = self.config["model"]

        # Resolve absolute project root for consistent cross-module path handling
        current_file = Path(__file__).resolve()
        main_dir_path = current_file.parent.parent.parent.parent

        # Configure structured logging with rotation-ready file path
        logs_dir = main_dir_path / self.config["storage"]["logs_dir"] / "senti_llm.log"
        self.logger = setup_logger(__name__, logs_dir)

        # Initialize JSON grammar constraint to enforce valid structured output
        # Grammar rejection debugging can be enabled by setting verbose=True
        self.grammar = LlamaGrammar.from_string(
            model_cfg["json_grammar"], verbose=False  # Set True for debugging grammar rejections
        )

        # Load model via HuggingFace Hub with memory-efficient configuration
        # Critical parameters for 4GB VRAM optimization:
        # - n_gpu_layers=-1: Offload all compatible layers to GPU for inference speed
        # - use_mmap=True: Memory-map weights to minimize RAM footprint during load
        # - use_mlock=False: Permit OS swap to avoid OOM crashes on memory-constrained systems
        # - n_ubatch: Controls micro-batch token processing for newer llama-cpp versions
        self.llm = Llama.from_pretrained(
            repo_id=model_cfg["hf_repo_id"],
            filename=model_cfg["filename"],
            n_ctx=model_cfg["n_ctx"],
            n_batch=model_cfg["n_batch"],  # Prompt eval chunk size (NOT multi-prompt batch)
            n_gpu_layers=model_cfg["n_gpu_layers"],  # -1 = offload all possible layers to GPU
            use_mmap=True,  # Memory-map weights (faster load, lower RAM)
            use_mlock=False,  # Allow OS swap for tight VRAM (critical for 4GB)
            verbose=False,
            # verbose=True,
            n_threads=6,  # CPU threads for prompt tokenization/embedding
            n_threads_batch=6,  # CPU threads for batched prompt processing
            n_ubatch=512,  # Micro-batch size for prompt tokens (newer llama-cpp)
        )

        # Generation parameters with grammar constraint for structured JSON output
        # Temperature and top_p control sampling randomness; max_tokens limits response length
        self.gen_params = {
            "temperature": model_cfg["temperature"],
            "top_p": model_cfg["top_p"],
            "max_tokens": model_cfg["max_new_tokens"],
            "grammar": self.grammar,  # ← KEY: Constrain sampling to valid JSON
        }

        # Store prompt templates for consistent formatting across inference calls
        self.system_prompt = model_cfg["sys_prompt"]
        self.user_prompt = model_cfg["usr_prompt"]

        self.pre_prompt = (
            f"<|im_start|>system\n{self.system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{self.user_prompt}<|im_end|>\n" + "<|im_start|>assistant\n{{"
        )

        self.logger.info(f"✓ Loaded GGUF model: {model_cfg['hf_repo_id']}")

    def pre_tokenize_prompts(self, text_list):
        """Pre-tokenize input texts using parallel processing for latency reduction.

        Leverages thread-safe C++ tokenization backend to preprocess prompts
        before inference, reducing per-item latency during batch processing.

        Args:
            text_list: List of input text strings to tokenize

        Returns:
            List of tokenized prompt sequences ready for model inference

        Note: add_bos=True ensures proper sequence initialization for first-turn
              prompts; thread pool size matches CPU thread configuration for balance.
        """

        # We use a thread pool because the C++ tokenization is thread-safe
        # and significantly faster than the model's forward pass.
        def tokenize_one(t):
            # add_bos=True is usually required for the first turn
            prompt = self.pre_prompt.format(text=t)
            return self.llm.tokenize(prompt.encode("utf-8"), add_bos=True)

        with ThreadPoolExecutor(max_workers=6) as executor:
            tokenized_prompts = list(executor.map(tokenize_one, text_list))

        return tokenized_prompts

    def _parse_llm_output(self, raw: str) -> List[EntitySentiment]:
        """Parse raw LLM output into structured EntitySentiment objects.

        Extracts JSON content from potentially noisy model output using regex,
        validates required fields, and constructs typed result objects with
        safe defaults for missing values.

        Args:
            raw: Raw text output string from the language model

        Returns:
            List of EntitySentiment objects parsed from valid JSON entries

        Note: Silently skips malformed or incomplete entries to maintain pipeline
              robustness; returns empty list on JSON parsing failures.
        """
        try:
            # Extract JSON object from raw output, handling potential wrapper text or noise
            match = re.search(r"\{[\s\S]*\}", raw.strip())
            if not match:
                return []
            data = json.loads(match.group(0))
            results = []
            for ent in data.get("entities", []):
                try:
                    results.append(
                        EntitySentiment(
                            entity_name=ent["name"].strip(),
                            sentiment_score=float(ent.get("sentiment", 0)),
                            contextual_weight=float(ent.get("weight", 0.5)),
                        )
                    )
                except (KeyError, ValueError):
                    # Skip entries with missing required fields or invalid numeric conversions
                    continue
            return results
        except (json.JSONDecodeError, AttributeError):
            # Return empty list on JSON parsing failures to avoid pipeline interruption
            return []

    def generate_sentiment_batch(self, texts: List[str]) -> List[EntitySentiment]:
        """Process a batch of texts and extract entity-level sentiment predictions.

        Iterates through input texts sequentially with progress tracking, applying
        grammar-constrained generation and structured output parsing for each item.
        Results are aggregated into a flattened list for downstream consumption.

        Args:
            texts: List of input text strings for sentiment analysis

        Returns:
            Flattened list of EntitySentiment objects across all input texts

        Note: llama-cpp-python does not support true multi-prompt batching at the
              model level. Efficiency gains come from GGUF quantization and GPU
              offloading, not batched matrix operations across prompts.
        """
        if not texts:
            return []

        all_results: List[EntitySentiment] = []

        # Pre-tokenize all prompts to reduce per-item inference latency
        tokenized_prompts = self.pre_tokenize_prompts(texts)

        # Process each text sequentially with progress indicator for user feedback
        for i in tqdm(range(0, len(texts)), desc="Sentiment", unit="doc", leave=False):
            try:
                # Execute inference with pre-tokenized input and grammar constraints
                # stream=False ensures entire generation completes in C++ backend for efficiency
                output = self.llm(
                    tokenized_prompts[i],  # Must start with the EXACT same system prompt string
                    stream=False,  # Executes the entire loop in C++
                    **self.gen_params,
                )
                raw_text = output["choices"][0]["text"].strip()

                # Parse and validate structured output before aggregation
                results = self._parse_llm_output(raw_text)
                all_results.extend(results)
            except Exception as e:
                # Log inference errors without halting the entire batch processing pipeline
                self.logger.warning(f"Inference error: {e}")
                continue
        return all_results
