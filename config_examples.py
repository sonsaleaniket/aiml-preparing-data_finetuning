"""
Example configuration file for the AI/ML data preparation pipeline.
"""

from src.config.settings import PipelineConfig, DataConfig, TokenizerConfig, AugmentationConfig, SentimentMappingConfig

# Example 1: Default Configuration
default_config = PipelineConfig()

# Example 2: Custom Configuration for Large Dataset
large_dataset_config = PipelineConfig(
    data=DataConfig(
        train_data_path="data/large_train.csv",
        test_data_path="data/large_test.csv",
        max_length=512,  # Longer sequences for complex texts
        missing_value_placeholder="[UNK]"
    ),
    tokenizer=TokenizerConfig(
        model_name="bert-large-uncased",  # Use larger model
        max_length=512
    ),
    augmentation=AugmentationConfig(
        synonym_replacement_probability=0.15,  # Lower probability for large datasets
        random_seed=42
    )
)

# Example 3: Fast Processing Configuration
fast_config = PipelineConfig(
    data=DataConfig(
        max_length=64  # Shorter sequences for faster processing
    ),
    tokenizer=TokenizerConfig(
        model_name="bert-base-uncased",
        max_length=64
    ),
    augmentation=AugmentationConfig(
        synonym_replacement_probability=0.1  # Lower augmentation for speed
    )
)

# Example 4: High Quality Configuration
high_quality_config = PipelineConfig(
    data=DataConfig(
        max_length=256
    ),
    tokenizer=TokenizerConfig(
        model_name="bert-base-uncased",
        max_length=256
    ),
    augmentation=AugmentationConfig(
        synonym_replacement_probability=0.3,  # Higher augmentation
        random_seed=123
    ),
    sentiment_mapping=SentimentMappingConfig(
        high_value=1.0,
        medium_value=0.5,
        low_value=0.0
    )
)

# Example 5: Custom Output Configuration
custom_output_config = PipelineConfig(
    output_dir="custom_output",
    save_processed_data=True,
    save_tokenized_data=True
)

if __name__ == "__main__":
    # Print configuration examples
    print("Available configuration examples:")
    print("1. default_config")
    print("2. large_dataset_config")
    print("3. fast_config")
    print("4. high_quality_config")
    print("5. custom_output_config")
    
    # Example usage
    print("\nExample usage:")
    print("from src.pipeline.data_pipeline import DataPreparationPipeline")
    print("pipeline = DataPreparationPipeline(large_dataset_config)")
    print("results = pipeline.run_full_pipeline()")
