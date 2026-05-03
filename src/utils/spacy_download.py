# =============================================================================
# Automated spaCy Model Validation & Initialization
# =============================================================================

import subprocess
import sys
import spacy

# =============================================================================
# Model Initialization & Validation
# =============================================================================
def check_spacy_model_installed(model_name: str = "en_core_web_md"):
    """
    Verifies the presence of a specified spaCy model and installs it if missing.
    
    Executes a quick validation test after loading the model to ensure
    basic functionality. Terminates the script if any step fails.
    
    Args:
        model_name: Name of the spaCy model to verify or install.
    
    Returns:
        None. Exits the process on failure or proceeds with validation.
    
    Note: Requires internet access for automatic downloads. Uses the current 
          Python executable to ensure environment consistency.
    """
    def check_model(model_name: str):
        """
        Checks if a spaCy model is installed and installs it if necessary.
        
        Attempts to load the specified model. If unavailable, triggers an
        automated download via the Python package manager interface.
        
        Args:
            model_name: Identifier for the spaCy language model.
        
        Returns:
            The initialized spaCy pipeline object.
        
        Note: Raises RuntimeError if the download process fails or the model
              cannot be loaded after installation.
        """
        # Attempt to load the model directly to avoid unnecessary network requests.
        try:
            nlp = spacy.load(model_name)
            # Log successful cache retrieval to confirm immediate availability.
            print(f"✅ Model '{model_name}' is already installed.")
            return nlp
        except OSError:
            # Log fallback behavior when local installation is missing.
            print(f"⚠️ Model '{model_name}' not found. Attempting to download...")

        # Construct command to invoke the spaCy download module within the current environment.
        cmd = [sys.executable, "-m", "spacy", "download", model_name]
        
        try:
            # Execute download synchronously to block execution until completion.
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            # Output installer logs for troubleshooting or progress verification.
            print(result.stdout) 
        except subprocess.CalledProcessError as e:
            # Propagate a descriptive error when the external process fails.
            raise RuntimeError(
                f"Failed to download '{model_name}'. Exit code: {e.returncode}\n"
                f"Error output: {e.stderr}"
            ) from e

        # Re-attempt loading to confirm the package manager completed successfully.
        try:
            nlp = spacy.load(model_name)
            # Log successful installation to confirm downstream readiness.
            print(f"✅ Model '{model_name}' downloaded and loaded successfully!")
            return nlp
        except OSError as e:
            # Handle edge cases where installation completes but model registration fails.
            raise RuntimeError(
                f"Download finished but failed to load '{model_name}'. "
                "There may be a version compatibility issue."
            ) from e

    try:
        # Retrieve the initialized pipeline for immediate downstream usage.
        nlp = check_model(model_name=model_name)
        
        # Execute a minimal processing test to validate pipeline integrity.
        doc = nlp("Spacy is now ready to use without manual installation steps.")
        # Display extracted text to confirm successful tokenization.
        print(f"\nProcessed text: {doc.text}")
        # Display recognized entities to verify named entity recognition is active.
        print(f"Entities found: {[(ent.text, ent.label_) for ent in doc.ents]}")
        
    except Exception as err:
        # Log fatal exceptions before terminating to prevent silent failures.
        print(f"\n❌ Critical Error: {err}")
        sys.exit(1)


# =============================================================================
# Entry Point
# =============================================================================
if __name__ == "__main__":
    check_spacy_model_installed()