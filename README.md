# AI/ML Data Preparation Pipeline

A clean architecture implementation for preparing tweet emotion intensity data for AI/ML fine-tuning.

## 🏗️ Architecture Overview

This project follows clean architecture principles with clear separation of concerns:

```
src/
├── config/           # Configuration management
├── data/            # Data processing modules
│   ├── loaders/     # Data loading utilities
│   ├── processors/  # Text processing and sentiment mapping
│   └── augmentation/ # Text augmentation utilities
├── models/          # Model-related utilities
│   └── tokenizers/  # Tokenization services
├── pipeline/        # Main pipeline orchestration
└── utils/           # Utility functions
```

## 🚀 Features

- **Clean Architecture**: Modular, maintainable, and testable code structure
- **Text Processing**: URL removal, HTML tag cleaning, punctuation handling
- **Sentiment Mapping**: Convert categorical sentiment to numeric values
- **Text Augmentation**: Synonym replacement using NLTK WordNet
- **BERT Tokenization**: Ready-to-use tokenized data for transformer models
- **Configuration Management**: Centralized, type-safe configuration
- **Comprehensive Logging**: Detailed logging throughout the pipeline
- **Data Validation**: Robust data validation and error handling

## 📋 Requirements

- Python 3.8+
- pandas >= 2.0.0
- transformers >= 4.30.0
- nltk >= 3.8.0
- torch >= 2.0.0
- numpy >= 1.24.0

## 🛠️ Installation

1. Clone the repository:
```bash
git clone https://github.com/sonsaleaniket/aiml-preparing-data_finetuning.git
cd aiml_preparing_data_finetuning
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download NLTK WordNet corpus:
```bash
python -c "import nltk; nltk.download('wordnet')"
```

## 📊 Data Format

The pipeline expects CSV files with the following structure:

**Training Data (`data/train.csv`)**:
- `tweet`: Raw tweet text
- `sentiment_intensity`: Sentiment intensity (high/medium/low)

**Test Data (`data/test.csv`)**:
- Same structure as training data

## 🎯 Usage

### Basic Usage

Run the complete pipeline with default configuration:

```bash
python main.py
```

### Programmatic Usage

```python
from src.config.settings import PipelineConfig
from src.pipeline.data_pipeline import DataPreparationPipeline

# Use default configuration
pipeline = DataPreparationPipeline()
results = pipeline.run_full_pipeline()

# Access processed data
train_data = results['train_data']
test_data = results['test_data']
tensor_data = results['tensor_data']
```

### Custom Configuration

```python
from src.config.settings import PipelineConfig, DataConfig, TokenizerConfig

# Create custom configuration
config = PipelineConfig()
config.data.max_length = 256
config.tokenizer.model_name = "bert-large-uncased"
config.augmentation.synonym_replacement_probability = 0.3

# Run pipeline with custom config
pipeline = DataPreparationPipeline(config)
results = pipeline.run_full_pipeline()
```

## 🔧 Configuration

The pipeline uses dataclass-based configuration for type safety and validation:

### Data Configuration
- `train_data_path`: Path to training data
- `test_data_path`: Path to test data
- `text_column`: Name of text column
- `sentiment_column`: Name of sentiment column
- `max_length`: Maximum sequence length
- `missing_value_placeholder`: Placeholder for missing values

### Tokenizer Configuration
- `model_name`: BERT model name
- `padding`: Enable padding
- `truncation`: Enable truncation
- `return_tensors`: Return tensor format

### Augmentation Configuration
- `synonym_replacement_probability`: Probability of synonym replacement
- `random_seed`: Random seed for reproducibility

## 📁 Output

The pipeline generates the following outputs in the `output/` directory:

- `processed_train.csv`: Processed training data
- `processed_test.csv`: Processed test data
- `tokenized_data.pt`: PyTorch tensors for model training

## 🧪 Pipeline Steps

1. **Data Loading**: Load and validate CSV datasets
2. **Text Processing**: Clean text (remove URLs, HTML, punctuation)
3. **Sentiment Mapping**: Convert categorical sentiment to numeric values
4. **Text Augmentation**: Apply synonym replacement for data augmentation
5. **Tokenization**: Tokenize text using BERT tokenizer
6. **Tensor Conversion**: Convert to PyTorch tensors
7. **Data Persistence**: Save processed data and tensors

## 🔍 Monitoring and Logging

The pipeline provides comprehensive logging:

- Data loading statistics
- Processing progress
- Validation results
- Error handling and recovery
- Performance metrics

## 🧩 Extensibility

The clean architecture makes it easy to extend:

- **New Data Loaders**: Implement custom data loading logic
- **Additional Processors**: Add new text processing steps
- **Different Tokenizers**: Support other tokenization models
- **Custom Augmentation**: Implement new augmentation strategies

## 🐛 Troubleshooting

### Common Issues

1. **NLTK WordNet Error**: Download WordNet corpus
   ```bash
   python -c "import nltk; nltk.download('wordnet')"
   ```

2. **Missing Data Files**: Ensure `data/train.csv` and `data/test.csv` exist

3. **Memory Issues**: Reduce `max_length` in configuration for large datasets

### Debug Mode

Enable debug logging for detailed information:

```python
from src.utils.logging_utils import setup_logging
logger = setup_logging(level="DEBUG")
```

## 🤝 Contributing

1. Follow the clean architecture principles
2. Add comprehensive docstrings
3. Include type hints
4. Write unit tests for new modules
5. Update documentation

## 📄 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- Dataset: [Tweet Emotion Intensity Dataset](https://huggingface.co/datasets/stepp1/tweet_emotion_intensity)
- BERT Tokenizer: Hugging Face Transformers
- Text Processing: NLTK and pandas
