"""
Main pipeline orchestrator for AI/ML data preparation.
"""

import pandas as pd
import torch
from typing import Tuple, Dict, Any, Optional
import logging
from pathlib import Path

from ..config.settings import PipelineConfig
from ..data.loaders.csv_loader import DataLoader
from ..data.processors.text_processor import TextProcessor
from ..data.processors.sentiment_mapper import SentimentMapper
from ..data.augmentation.text_augmenter import TextAugmenter
from ..models.tokenizers.bert_tokenizer import BertTokenizationService
from ..utils.logging_utils import setup_logging, get_data_summary, print_data_summary, ensure_directory_exists

logger = logging.getLogger(__name__)


class DataPreparationPipeline:
    """Main pipeline for preparing AI/ML data."""
    
    def __init__(self, config: Optional[PipelineConfig] = None):
        """
        Initialize the data preparation pipeline.
        
        Args:
            config: Pipeline configuration (uses default if None)
        """
        self.config = config or PipelineConfig()
        self.logger = logger
        
        # Initialize components
        self.data_loader = DataLoader(self.config.data)
        self.text_processor = TextProcessor()
        self.sentiment_mapper = SentimentMapper(self.config.sentiment_mapping)
        self.text_augmenter = TextAugmenter(self.config.augmentation)
        self.tokenizer_service = BertTokenizationService(self.config.tokenizer)
        
        # Ensure output directory exists
        ensure_directory_exists(self.config.output_dir)
        
        self.logger.info("Data preparation pipeline initialized")
    
    def run_full_pipeline(self) -> Dict[str, Any]:
        """
        Run the complete data preparation pipeline.
        
        Returns:
            Dictionary containing processed data and metadata
        """
        self.logger.info("Starting full data preparation pipeline")
        
        try:
            # Step 1: Load data
            train_data, test_data = self.load_data()
            
            # Step 2: Process text
            train_data, test_data = self.process_text(train_data, test_data)
            
            # Step 3: Map sentiment values
            train_data, test_data = self.map_sentiment_values(train_data, test_data)
            
            # Step 4: Augment text
            train_data, test_data = self.augment_text(train_data, test_data)
            
            # Step 5: Tokenize data
            tokenized_data = self.tokenize_data(train_data, test_data)
            
            # Step 6: Convert to tensors
            tensor_data = self.convert_to_tensors(train_data, test_data, tokenized_data)
            
            # Step 7: Save processed data (if configured)
            if self.config.save_processed_data:
                self.save_processed_data(train_data, test_data)
            
            if self.config.save_tokenized_data:
                self.save_tokenized_data(tensor_data)
            
            # Prepare results
            results = {
                "train_data": train_data,
                "test_data": test_data,
                "tokenized_data": tokenized_data,
                "tensor_data": tensor_data,
                "config": self.config,
                "pipeline_info": self._get_pipeline_info()
            }
            
            self.logger.info("Data preparation pipeline completed successfully")
            return results
            
        except Exception as e:
            self.logger.error(f"Pipeline failed: {str(e)}")
            raise
    
    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load and validate datasets."""
        self.logger.info("Loading datasets...")
        
        train_data, test_data = self.data_loader.load_datasets()
        
        # Preview data
        self.data_loader.preview_data(train_data, "Training Data")
        self.data_loader.preview_data(test_data, "Test Data")
        
        return train_data, test_data
    
    def process_text(self, train_data: pd.DataFrame, test_data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Process and clean text data."""
        self.logger.info("Processing text data...")
        
        # Process training data
        train_data = self.text_processor.process_dataframe(
            train_data, 
            self.config.data.text_column, 
            "cleaned_text"
        )
        train_data = self.text_processor.handle_missing_values(
            train_data, 
            "cleaned_text", 
            self.config.data.missing_value_placeholder
        )
        
        # Process test data
        test_data = self.text_processor.process_dataframe(
            test_data, 
            self.config.data.text_column, 
            "cleaned_text"
        )
        test_data = self.text_processor.handle_missing_values(
            test_data, 
            "cleaned_text", 
            self.config.data.missing_value_placeholder
        )
        
        return train_data, test_data
    
    def map_sentiment_values(self, train_data: pd.DataFrame, test_data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Map sentiment intensity values to numeric format."""
        self.logger.info("Mapping sentiment values...")
        
        # Map training data
        train_data = self.sentiment_mapper.process_dataframe(
            train_data, 
            self.config.data.sentiment_column
        )
        train_data = self.sentiment_mapper.remove_invalid_sentiments(
            train_data, 
            self.config.data.sentiment_column
        )
        
        # Map test data
        test_data = self.sentiment_mapper.process_dataframe(
            test_data, 
            self.config.data.sentiment_column
        )
        
        # Check if test data has any valid sentiment values
        valid_test_count = test_data[self.config.data.sentiment_column].notna().sum()
        if valid_test_count == 0:
            self.logger.warning("Test data has no valid sentiment values. Skipping test data processing.")
            # Create empty DataFrame with same structure
            test_data = pd.DataFrame(columns=train_data.columns)
        else:
            test_data = self.sentiment_mapper.remove_invalid_sentiments(
                test_data, 
                self.config.data.sentiment_column
            )
        
        return train_data, test_data
    
    def augment_text(self, train_data: pd.DataFrame, test_data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Augment text data using synonym replacement."""
        self.logger.info("Augmenting text data...")
        
        # Augment training data
        train_data = self.text_augmenter.process_dataframe(
            train_data, 
            "cleaned_text", 
            "augmented_text"
        )
        
        # Augment test data
        test_data = self.text_augmenter.process_dataframe(
            test_data, 
            "cleaned_text", 
            "augmented_text"
        )
        
        return train_data, test_data
    
    def tokenize_data(self, train_data: pd.DataFrame, test_data: pd.DataFrame) -> Dict[str, Any]:
        """Tokenize text data."""
        self.logger.info("Tokenizing data...")
        
        # Tokenize training data
        train_texts = train_data['cleaned_text'].tolist()
        train_tokenized = self.tokenizer_service.tokenize_texts(train_texts)
        
        # Tokenize test data (if available)
        if len(test_data) > 0:
            test_texts = test_data['cleaned_text'].tolist()
            test_tokenized = self.tokenizer_service.tokenize_texts(test_texts)
        else:
            self.logger.info("Skipping test data tokenization (no valid test data)")
            test_tokenized = None
        
        # Preview tokenization
        self.tokenizer_service.preview_tokenization(train_texts[:3])
        
        return {
            "train": train_tokenized,
            "test": test_tokenized
        }
    
    def convert_to_tensors(self, train_data: pd.DataFrame, test_data: pd.DataFrame, 
                          tokenized_data: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Convert processed data to PyTorch tensors."""
        self.logger.info("Converting to tensors...")
        
        # Convert sentiment labels to tensors
        train_labels = torch.tensor(train_data[self.config.data.sentiment_column].tolist())
        
        tensor_data = {
            "train_input_ids": tokenized_data["train"]["input_ids"],
            "train_attention_mask": tokenized_data["train"]["attention_mask"],
            "train_labels": train_labels
        }
        
        # Add test data tensors if available
        if tokenized_data["test"] is not None and len(test_data) > 0:
            test_labels = torch.tensor(test_data[self.config.data.sentiment_column].tolist())
            tensor_data.update({
                "test_input_ids": tokenized_data["test"]["input_ids"],
                "test_attention_mask": tokenized_data["test"]["attention_mask"],
                "test_labels": test_labels
            })
        else:
            self.logger.info("No test data tensors created (no valid test data)")
        
        return tensor_data
    
    def save_processed_data(self, train_data: pd.DataFrame, test_data: pd.DataFrame) -> None:
        """Save processed data to files."""
        self.logger.info("Saving processed data...")
        
        train_path = Path(self.config.output_dir) / "processed_train.csv"
        test_path = Path(self.config.output_dir) / "processed_test.csv"
        
        train_data.to_csv(train_path, index=False)
        test_data.to_csv(test_path, index=False)
        
        self.logger.info(f"Saved processed data to {self.config.output_dir}")
    
    def save_tokenized_data(self, tensor_data: Dict[str, torch.Tensor]) -> None:
        """Save tokenized data to files."""
        self.logger.info("Saving tokenized data...")
        
        tensor_path = Path(self.config.output_dir) / "tokenized_data.pt"
        torch.save(tensor_data, tensor_path)
        
        self.logger.info(f"Saved tokenized data to {tensor_path}")
    
    def _get_pipeline_info(self) -> Dict[str, Any]:
        """Get pipeline information and statistics."""
        return {
            "config": {
                "data_config": self.config.data.__dict__,
                "tokenizer_config": self.config.tokenizer.__dict__,
                "augmentation_config": self.config.augmentation.__dict__,
                "sentiment_mapping_config": self.config.sentiment_mapping.__dict__
            },
            "tokenizer_info": self.tokenizer_service.get_tokenizer_info()
        }
