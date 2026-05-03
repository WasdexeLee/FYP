# =============================================================================
# Data Archiver Module
# =============================================================================

"""
Handles archiving files and folders to ZIP format with size-based splitting.

This module provides functionality to compress directory contents into split ZIP
archives using external zip utility, with configurable storage paths and logging.
"""

# =============================================================================
# Imports & Configuration
# =============================================================================

# Standard library imports for file operations and external command execution.
import shutil
import subprocess

# Local Modules 
# Extend Python path to enable imports from project root; required due to nested module structure.
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))

from utils.setup_utils import load_config, setup_logger


# =============================================================================
# DataArchiver Class
# =============================================================================

class DataArchiver:
    """
    Archive files and folders to split ZIP format with size limits.
    
    This class manages the archival process including directory preparation,
    split archive creation using external zip utility, and logging of operations.
    
    Attributes:
        config (dict): Loaded configuration dictionary containing storage paths.
        source_dir (str): Absolute path to directory containing data to archive.
        archival_dir (str): Absolute path where archive files will be stored.
        logger (logging.Logger): Configured logger instance for this module.
    """
    
    def __init__(self, config_path: str):
        """
        Initialize the DataArchiver with configuration settings.
        
        Args:
            config_path (str): Path to the configuration file containing storage settings.
        
        Returns:
            None
        
        Note:
            The source_dir and archival_dir paths are constructed relative to the
            main project directory, not the current working directory, to ensure
            consistent behavior regardless of execution context.
        """
        self.config = load_config(config_path)
        
        # Navigate up four directory levels to reach project root; ensures paths resolve correctly from nested module location.
        main_dir_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))

        self.source_dir = os.path.join(main_dir_path, self.config['storage']['data_dir'])
        self.archival_dir = os.path.join(main_dir_path, self.config['storage']['data_archival_dir'])

        # Initialize logger with file handler to persist archival operation records for auditing and debugging.
        logs_dir = os.path.join(main_dir_path, self.config['storage']['logs_dir'], 'data_archiver.log')
        self.logger = setup_logger(__name__, logs_dir)


    def _clear_archival_directory(self):
        """
        Remove all existing files and subdirectories from the archival directory.
        
        This ensures each archival run starts with a clean output directory to
        prevent accumulation of old archive files and avoid naming conflicts.
        
        Returns:
            None
        """
        self.logger.info(f"Clearing archival directory: {self.archival_dir}")
        
        if not os.path.exists(self.archival_dir):
            os.makedirs(self.archival_dir, exist_ok=True)
            self.logger.info(f"Created archival directory: {self.archival_dir}")
            return
        
        for item in os.listdir(self.archival_dir):
            item_path = os.path.join(self.archival_dir, item)
            if os.path.isfile(item_path):
                os.remove(item_path)
                self.logger.debug(f"Removed file: {item_path}")
            elif os.path.isdir(item_path):
                # Use shutil.rmtree for recursive deletion to handle nested directory structures safely.
                shutil.rmtree(item_path)
                self.logger.debug(f"Removed directory: {item_path}")
        
        self.logger.info("Archival directory cleared successfully")

    def _create_split_zip(self, source_path: str, archive_name: str):
        """
        Create a split ZIP archive using the system 'zip' utility.
        
        Args:
            source_path (str): Path to the file or directory to archive.
            archive_name (str): Base name for the output archive file (without extension).
        
        Returns:
            None
        
        Note:
            Archives are split into 49MB chunks to ensure compatibility with
            filesystems and transfer protocols that have size limitations.
            Requires 'zip' utility to be installed on the system.
        """
        # Extract parent directory and item name to archive relative paths only, avoiding absolute path leakage in ZIP contents.
        parent_dir = os.path.abspath(os.path.dirname(source_path))
        target_item = os.path.basename(source_path)
        
        # Resolve absolute output path to guarantee archives are written to the configured archival directory.
        archive_path = os.path.abspath(os.path.join(self.archival_dir, f"{archive_name}.zip"))
        
        # NOTE: Debug logging for individual item archival intentionally disabled to reduce log verbosity during bulk operations.

        try:
            # Construct zip command: -s 49m enables split archives for portability; -r ensures recursive directory inclusion.
            cmd = [
                'zip', 
                '-s', '49m', 
                '-r', 
                archive_path, 
                target_item
            ]
            
            # Execute from parent directory context so ZIP stores relative paths, improving archive portability and extraction behavior.
            subprocess.run(
                cmd, 
                cwd=parent_dir,  # This prevents full paths from being stored
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            
            self.logger.info(f"Successfully created split archive: {archive_name}")

        except subprocess.CalledProcessError as e:
            self.logger.error(f"Zip failed: {e.stderr}")
        except FileNotFoundError:
            self.logger.error("The 'zip' utility was not found. Install via 'sudo apt install zip'.")


    def archive_data(self):
        """
        Archive all items in the source directory without recursive traversal.
        
        Processes each file and subdirectory in the source directory as a separate
        archive. Does not descend into subdirectories to archive their contents
        individually, preserving logical separation of data units.
        
        Returns:
            None
        
        Note:
            Each item becomes its own split ZIP archive. Large directories will
            be archived as a single unit with internal recursion handled by zip.
        """
        self.logger.info(f"Starting archival process for directory: {self.source_dir}")
        self.logger.info(f"Archives will be saved to: {self.archival_dir}")
        
        # Ensure clean state by removing prior archival outputs before starting new run.
        self._clear_archival_directory()
        
        if not os.path.exists(self.source_dir):
            raise FileNotFoundError(f"Source directory does not exist: {self.source_dir}")
        
        items_processed = 0
        
        for item in os.listdir(self.source_dir):
            item_path = os.path.join(self.source_dir, item)
            
            if os.path.isfile(item_path) or os.path.isdir(item_path):
                # Remove file extension from archive name to maintain consistent naming convention across files and directories.
                archive_name = f"{os.path.splitext(item)[0]}"
                
                self.logger.info(f"Archiving: {item_path}")
                self._create_split_zip(item_path, archive_name)
                
                items_processed += 1
        
        self.logger.info(f"Successfully archived {items_processed} items from {self.source_dir}")


    def run_archival_pipeline(self) -> str:
        """
        Execute the complete data archival workflow.
        
        Returns:
            str: Absolute path to the directory containing the generated archive files.
        
        Note:
            This method orchestrates the full pipeline including directory
            preparation and archival execution. It is the primary entry point
            for running the archival process and should be called after initialization.
        """
        self.logger.info("Starting data archival pipeline")
        
        # Delegate archival logic to dedicated method for separation of concerns and testability.
        self.logger.info(f"Starting archival for directory: {self.source_dir}")
        self.archive_data()
        
        self.logger.info(f"Data archival pipeline completed. Archives saved to: {self.archival_dir}")

        return self.archival_dir