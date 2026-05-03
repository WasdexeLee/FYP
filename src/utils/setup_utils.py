# =============================================================================
# SETUP UTILITIES
# =============================================================================

"""
Setup utilities for configuration loading and logging initialization.

This module provides shared utility functions for loading YAML configuration 
files and configuring standardized loggers across the project.
"""

import os
import logging
import yaml
from typing import Dict


# =============================================================================
# CONFIGURATION LOADING
# =============================================================================

def load_config(config_path: str) -> Dict:
    """
    Load and parse configuration settings from a YAML file.
    
    This function reads a YAML configuration file and returns its contents 
    as a dictionary for use throughout the application.
    
    Args:
        config_path: Filesystem path to the YAML configuration file.
        
    Returns:
        Dictionary containing the parsed configuration key-value pairs.
        
    Note:
        Ensure the config file exists and is readable to avoid FileNotFoundError.
    """
    with open(config_path, 'r') as file:
        # Use safe_load to prevent arbitrary code execution from untrusted YAML
        config = yaml.safe_load(file)
    return config


# =============================================================================
# LOGGING SETUP
# =============================================================================

def setup_logger(name: str, log_file_path: str, level: int = logging.INFO) -> logging.Logger:
    """
    Initialize and configure a logger with file output handler.
    
    Creates a logger instance with the specified name, attaches a file handler 
    for persistent logging, and applies a standardized format for log messages.
    
    Args:
        name: Unique identifier for the logger instance.
        log_file_path: Destination filepath for log output.
        level: Logging severity threshold (default: logging.INFO).
        
    Returns:
        Configured logger instance ready for use.
        
    Note:
        Subsequent calls with the same logger name will return the existing 
        instance to prevent duplicate handlers.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Prevent adding multiple handlers if logger already configured
    if logger.handlers:
        return logger
    
    # Create logs directory if it doesn't exist to avoid FileNotFoundError
    logs_dir = os.path.dirname(log_file_path)
    os.makedirs(logs_dir, exist_ok=True)
    
    # Set up file handler with specified log level
    log_handler = logging.FileHandler(log_file_path)
    log_handler.setLevel(level)
    
    # Create formatter with timestamp, logger name, level, and message
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    log_handler.setFormatter(formatter)
    
    # Attach handler to logger to enable file output
    logger.addHandler(log_handler)
    
    return logger