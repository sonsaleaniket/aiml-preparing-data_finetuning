"""
Utility functions for logging and data validation.
"""

import logging
import sys
from pathlib import Path
from typing import Optional, Dict, Any
import pandas as pd
import torch


def setup_logging(level: str = "INFO", log_file: Optional[str] = None) -> logging.Logger:
    """
    Set up logging configuration.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional log file path
        
    Returns:
        Configured logger
    """
    # Create logger
    logger = logging.getLogger("aiml_pipeline")
    logger.setLevel(getattr(logging, level.upper()))
    
    # Remove existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def validate_dataframe(data: pd.DataFrame, required_columns: list, 
                      name: str = "DataFrame") -> None:
    """
    Validate DataFrame structure and content.
    
    Args:
        data: DataFrame to validate
        required_columns: List of required column names
        name: Name of the DataFrame for error messages
        
    Raises:
        ValueError: If validation fails
    """
    if data is None:
        raise ValueError(f"{name} is None")
    
    if data.empty:
        raise ValueError(f"{name} is empty")
    
    missing_columns = [col for col in required_columns if col not in data.columns]
    if missing_columns:
        raise ValueError(f"{name} missing required columns: {missing_columns}")


def save_tensor_data(tensor_data: Dict[str, torch.Tensor], file_path: str) -> None:
    """
    Save tensor data to file.
    
    Args:
        tensor_data: Dictionary of tensors to save
        file_path: Path to save the data
    """
    try:
        torch.save(tensor_data, file_path)
        logging.getLogger("aiml_pipeline").info(f"Saved tensor data to {file_path}")
    except Exception as e:
        logging.getLogger("aiml_pipeline").error(f"Failed to save tensor data: {str(e)}")
        raise


def load_tensor_data(file_path: str) -> Dict[str, torch.Tensor]:
    """
    Load tensor data from file.
    
    Args:
        file_path: Path to load the data from
        
    Returns:
        Dictionary of loaded tensors
    """
    try:
        tensor_data = torch.load(file_path)
        logging.getLogger("aiml_pipeline").info(f"Loaded tensor data from {file_path}")
        return tensor_data
    except Exception as e:
        logging.getLogger("aiml_pipeline").error(f"Failed to load tensor data: {str(e)}")
        raise


def get_data_summary(data: pd.DataFrame, name: str = "Dataset") -> Dict[str, Any]:
    """
    Get summary statistics for a DataFrame.
    
    Args:
        data: DataFrame to summarize
        name: Name of the dataset
        
    Returns:
        Dictionary with summary statistics
    """
    summary = {
        "name": name,
        "shape": data.shape,
        "columns": list(data.columns),
        "dtypes": data.dtypes.to_dict(),
        "missing_values": data.isnull().sum().to_dict(),
        "memory_usage": data.memory_usage(deep=True).sum()
    }
    
    # Add numeric column statistics
    numeric_columns = data.select_dtypes(include=['number']).columns
    if len(numeric_columns) > 0:
        summary["numeric_summary"] = data[numeric_columns].describe().to_dict()
    
    return summary


def print_data_summary(summary: Dict[str, Any]) -> None:
    """
    Print formatted data summary.
    
    Args:
        summary: Summary dictionary from get_data_summary
    """
    logger = logging.getLogger("aiml_pipeline")
    
    logger.info(f"\n=== {summary['name']} Summary ===")
    logger.info(f"Shape: {summary['shape']}")
    logger.info(f"Columns: {summary['columns']}")
    logger.info(f"Memory usage: {summary['memory_usage'] / 1024 / 1024:.2f} MB")
    
    if summary['missing_values']:
        logger.info(f"Missing values: {summary['missing_values']}")
    
    if 'numeric_summary' in summary:
        logger.info("Numeric columns summary:")
        for col, stats in summary['numeric_summary'].items():
            logger.info(f"  {col}: mean={stats['mean']:.3f}, std={stats['std']:.3f}")


def ensure_directory_exists(path: str) -> None:
    """
    Ensure that a directory exists, create it if it doesn't.
    
    Args:
        path: Directory path to ensure exists
    """
    Path(path).mkdir(parents=True, exist_ok=True)
