"""
Configuration management for the AI/ML data preparation pipeline.
"""

import os
from dataclasses import dataclass
from typing import Dict, Any, Optional
from pathlib import Path


@dataclass
class DataConfig:
    """Configuration for data loading and processing."""
    train_data_path: str = "data/train.csv"
    test_data_path: str = "data/test.csv"
    text_column: str = "tweet"
    sentiment_column: str = "sentiment_intensity"
    max_length: int = 128
    missing_value_placeholder: str = "unknown"


@dataclass
class TokenizerConfig:
    """Configuration for tokenization."""
    model_name: str = "bert-base-uncased"
    max_length: int = 128
    padding: bool = True
    truncation: bool = True
    return_tensors: str = "pt"


@dataclass
class AugmentationConfig:
    """Configuration for text augmentation."""
    synonym_replacement_probability: float = 0.2
    random_seed: Optional[int] = None


@dataclass
class SentimentMappingConfig:
    """Configuration for sentiment intensity mapping."""
    high_value: float = 1.0
    medium_value: float = 0.5
    low_value: float = 0.0


@dataclass
class PipelineConfig:
    """Main configuration class for the entire pipeline."""
    data: DataConfig = None
    tokenizer: TokenizerConfig = None
    augmentation: AugmentationConfig = None
    sentiment_mapping: SentimentMappingConfig = None
    
    # Output configuration
    output_dir: str = "output"
    save_processed_data: bool = True
    save_tokenized_data: bool = True
    
    def __post_init__(self):
        """Post-initialization setup."""
        # Initialize with defaults if None
        if self.data is None:
            self.data = DataConfig()
        if self.tokenizer is None:
            self.tokenizer = TokenizerConfig()
        if self.augmentation is None:
            self.augmentation = AugmentationConfig()
        if self.sentiment_mapping is None:
            self.sentiment_mapping = SentimentMappingConfig()
        
        # Create output directory if it doesn't exist
        Path(self.output_dir).mkdir(exist_ok=True)
        
        # Validate paths
        if not os.path.exists(self.data.train_data_path):
            raise FileNotFoundError(f"Training data not found: {self.data.train_data_path}")
        if not os.path.exists(self.data.test_data_path):
            raise FileNotFoundError(f"Test data not found: {self.data.test_data_path}")


def load_config(config_dict: Optional[Dict[str, Any]] = None) -> PipelineConfig:
    """
    Load configuration from dictionary or use defaults.
    
    Args:
        config_dict: Optional dictionary with configuration overrides
        
    Returns:
        PipelineConfig instance
    """
    config = PipelineConfig()
    
    if config_dict:
        # Override default values with provided configuration
        for key, value in config_dict.items():
            if hasattr(config, key):
                setattr(config, key, value)
    
    return config


def get_default_config() -> PipelineConfig:
    """Get default configuration."""
    return PipelineConfig()
