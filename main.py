"""
Main script for AI/ML data preparation using clean architecture.
"""

import sys
import logging
from pathlib import Path

# Add src to Python path
sys.path.append(str(Path(__file__).parent / "src"))

from src.config.settings import PipelineConfig, get_default_config
from src.pipeline.data_pipeline import DataPreparationPipeline
from src.utils.logging_utils import setup_logging


def main():
    """Main function to run the data preparation pipeline."""
    
    # Set up logging
    logger = setup_logging(level="INFO")
    logger.info("Starting AI/ML Data Preparation Pipeline")
    
    try:
        # Load configuration
        config = get_default_config()
        logger.info("Configuration loaded successfully")
        
        # Initialize pipeline
        pipeline = DataPreparationPipeline(config)
        
        # Run the full pipeline
        results = pipeline.run_full_pipeline()
        
        # Print summary
        logger.info("\n=== Pipeline Results Summary ===")
        logger.info(f"Training data shape: {results['train_data'].shape}")
        logger.info(f"Test data shape: {results['test_data'].shape}")
        logger.info(f"Training labels shape: {results['tensor_data']['train_labels'].shape}")
        
        if 'test_labels' in results['tensor_data']:
            logger.info(f"Test labels shape: {results['tensor_data']['test_labels'].shape}")
        else:
            logger.info("No test labels available (test data had no valid sentiment values)")
        
        logger.info("Pipeline completed successfully!")
        
    except Exception as e:
        logger.error(f"Pipeline failed with error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
