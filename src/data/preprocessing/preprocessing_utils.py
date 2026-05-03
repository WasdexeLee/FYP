# =============================================================================
# Utility Functions for Preprocessing Operations
# =============================================================================

"""
Utility functions for saving preprocessed data and managing common preprocessing tasks.

This module provides helper functions to persist scaler configurations and intermediate 
or final preprocessing results to disk, ensuring reproducibility and consistency 
between training and inference pipelines.
"""

# =============================================================================
# Imports & Configuration
# =============================================================================

import os
import pandas as pd
import yaml
from typing import Dict, Any

# Local Modules
# Extend Python path to enable imports from project root when module is executed independently.
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))

from utils.setup_utils import setup_logger


def save_scaler_param_config(scaler_params: Dict[str, Any], scaler_type: str, config_path: str = "config/scaler_config.yaml"):
    """
    Save scaler parameters to a YAML configuration file for inference-time reuse.
    
    This function ensures that preprocessing transformations applied during training 
    can be consistently replicated when processing new data in production.
    
    Args:
        scaler_params: Dictionary containing scaler parameters for specific columns or features.
        scaler_type: Type of scaler being saved. Must be one of: 'winsorization', 'etf_ohlc', 'etf_volume', 'macro'.
        config_path: Filesystem path to the YAML configuration file to update or create.
    
    Returns:
        None. Configuration is written directly to disk.
    
    Note:
        If the configuration file does not exist, a new one is initialized with empty sections 
        for all supported scaler types. Existing parameters are preserved and only the 
        relevant section is updated.
    """
    # Load existing configuration to preserve previously saved parameters across runs.
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    else:
        # Initialize new configuration structure with sections for all supported scaler types.
        config = {
            'winsorization_params': {},
            'etf_ohlc_scalers': {},
            'etf_volume_scalers': {},
            'macro_scalers': {}
        }
    
    # Update only the configuration section corresponding to the provided scaler type.
    if scaler_type == 'winsorization':
        config['winsorization_params'].update(scaler_params)
    elif scaler_type == 'etf_ohlc':
        config['etf_ohlc_scalers'].update(scaler_params)
    elif scaler_type == 'etf_volume':
        config['etf_volume_scalers'].update(scaler_params)
    elif scaler_type == 'macro':
        config['macro_scalers'].update(scaler_params)
    else:
        # Prevent silent failures by raising an explicit error for unsupported scaler types.
        raise ValueError(f"Invalid scaler type: {scaler_type}. Must be one of 'winsorization', 'etf_ohlc', 'etf_volume', 'macro'")
    
    # Write configuration to disk to ensure parameters are available for future inference runs.
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)


def save_data(data: pd.DataFrame, step_name: str, batch_name: str, 
              data_type: str, config) -> str:
    """
    Save a DataFrame to CSV using a standardized naming convention and directory structure.
    
    This function supports saving both final preprocessed datasets and intermediate 
    preprocessing snapshots, enabling auditability and debugging of the data pipeline.
    
    Args:
        data: DataFrame containing the data to be persisted to disk.
        step_name: Identifier for the preprocessing step (e.g., 'aligned', 'normalized') or 'final' for completed data.
        batch_name: Dataset split identifier (e.g., 'train', 'val', 'test', 'raw'). Optional; omit for step-level snapshots.
        data_type: Category of data being saved. Must be one of: 'etf', 'macro', 'combined'.
        config: Configuration dictionary containing storage paths and logging settings.
    
    Returns:
        Absolute filesystem path to the saved CSV file.
    
    Examples:
        # Save final preprocessed combined dataset for training split.
        save_data(df, 'final', 'train', 'combined', config)
        # Output: combined_final_train.csv
        
        # Save intermediate alignment snapshot for raw combined data.
        save_data(df, 'aligned', 'raw', 'combined', config)
        # Output: combined_aligned_raw.csv
        
        # Save normalized ETF features without batch specification.
        save_data(df, 'normalized', None, 'etf', config)
        # Output: etf_normalized.csv
    
    Note:
        The function derives the project root directory by traversing four levels up from 
        the current file. Ensure the script's location remains consistent relative to the 
        project structure, or adjust the path traversal logic accordingly.
    """
    # Retrieve configured storage paths to ensure data is saved to the correct location.
    processed_dirs = config['storage']['processed_dirs']
    
    # Map data_type to its corresponding subdirectory to maintain organized storage.
    if data_type == 'etf':
        subdir = processed_dirs['etf_features']
    elif data_type == 'macro':
        subdir = processed_dirs['macro_features']
    elif data_type == 'combined':
        subdir = processed_dirs['combined_features']
    else:
        # Fallback for unrecognized data types to prevent file save failures.
        subdir = processed_dirs['other_features']
    
    # Ensure the target directory exists before attempting to write the file.
    os.makedirs(subdir, exist_ok=True)
    
    # Construct filename using standardized convention for consistent file identification across the pipeline.
    if batch_name:
        filename = f"{data_type}_{step_name}_{batch_name}.csv"
    else:
        filename = f"{data_type}_{step_name}.csv"

    # Resolve project root to convert relative configuration paths into absolute filesystem paths.
    main_dir_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
    full_path = os.path.join(main_dir_path, subdir, filename)
    
    # Persist the DataFrame to CSV to make preprocessing results available for downstream pipeline stages.
    data.to_csv(full_path)

    # Resolve absolute path for log file to ensure logging works regardless of current working directory.
    # TODO: Refactor to cache main_dir_path to avoid redundant computation.
    main_dir_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
    logs_dir = os.path.join(main_dir_path, config['storage']['logs_dir'], 'preprocessor.log')
    logger = setup_logger(__name__, logs_dir)

    # Log successful save operation for pipeline monitoring and audit trails.
    logger.info(f"Saved {data_type} {step_name} {batch_name or ''} to {full_path}")
    
    return full_path