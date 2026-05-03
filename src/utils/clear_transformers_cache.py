# =============================================================================
# Cache Management Script
# =============================================================================
"""
Clear the local Hugging Face model and dataset cache directory.

This script safely removes cached framework files from the user home 
directory to free disk space or resolve corrupted cache states.

Note: This operation is irreversible. Removed models will be 
re-downloaded upon next execution.
"""

from pathlib import Path
import shutil


def clear_huggingface_cache() -> None:
    """
    Remove the Hugging Face hub cache directory.
    
    Verifies the existence of the cache path before attempting deletion 
    to prevent directory not found errors.
    
    Returns:
        None
    
    Note: Requires write permissions to the user home directory.
    """
    # Locate the standard cache directory for framework downloads
    cache_path = Path.home() / ".cache" / "huggingface" / "hub"

    # Check existence before removal to avoid unnecessary I/O overhead
    if cache_path.exists():
        # Recursively delete the directory tree to reclaim storage space
        shutil.rmtree(cache_path)
        print("Transformers cache cleaning success")


if __name__ == "__main__":
    try:
        clear_huggingface_cache()
    except Exception as e:
        # Intercept system-level or permission errors to prevent silent failure
        print(f"Cache cleaning error: {e}")