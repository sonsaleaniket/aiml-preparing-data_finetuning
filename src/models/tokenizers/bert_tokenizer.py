"""
Tokenization utilities using BERT tokenizer.
"""

import torch
from transformers import BertTokenizer
from typing import List, Dict, Any, Optional
import logging

from ...config.settings import TokenizerConfig

logger = logging.getLogger(__name__)


class BertTokenizationService:
    """Handles tokenization using BERT tokenizer."""
    
    def __init__(self, config: TokenizerConfig):
        """
        Initialize the tokenization service.
        
        Args:
            config: Tokenizer configuration
        """
        self.config = config
        self.logger = logger
        self.tokenizer = None
        
        # Initialize tokenizer
        self._initialize_tokenizer()
    
    def _initialize_tokenizer(self) -> None:
        """Initialize the BERT tokenizer."""
        try:
            self.tokenizer = BertTokenizer.from_pretrained(self.config.model_name)
            self.logger.info(f"Initialized BERT tokenizer with model: {self.config.model_name}")
        except Exception as e:
            self.logger.error(f"Failed to initialize tokenizer: {str(e)}")
            raise
    
    def tokenize_texts(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        """
        Tokenize a list of texts.
        
        Args:
            texts: List of texts to tokenize
            
        Returns:
            Dictionary containing tokenized data (input_ids, attention_mask, etc.)
        """
        if not self.tokenizer:
            raise RuntimeError("Tokenizer not initialized")
        
        try:
            # Tokenize the texts
            tokenized = self.tokenizer(
                texts,
                padding=self.config.padding,
                truncation=self.config.truncation,
                max_length=self.config.max_length,
                return_tensors=self.config.return_tensors
            )
            
            self.logger.info(f"Tokenized {len(texts)} texts")
            
            return tokenized
            
        except Exception as e:
            self.logger.error(f"Error during tokenization: {str(e)}")
            raise
    
    def tokenize_single_text(self, text: str) -> Dict[str, torch.Tensor]:
        """
        Tokenize a single text.
        
        Args:
            text: Text to tokenize
            
        Returns:
            Dictionary containing tokenized data
        """
        return self.tokenize_texts([text])
    
    def decode_tokens(self, token_ids: torch.Tensor) -> List[str]:
        """
        Decode token IDs back to text.
        
        Args:
            token_ids: Tensor of token IDs
            
        Returns:
            List of decoded texts
        """
        if not self.tokenizer:
            raise RuntimeError("Tokenizer not initialized")
        
        try:
            decoded_texts = self.tokenizer.decode(token_ids, skip_special_tokens=True)
            return decoded_texts
            
        except Exception as e:
            self.logger.error(f"Error during decoding: {str(e)}")
            raise
    
    def get_tokenizer_info(self) -> Dict[str, Any]:
        """
        Get information about the tokenizer.
        
        Returns:
            Dictionary with tokenizer information
        """
        if not self.tokenizer:
            return {"initialized": False}
        
        return {
            "initialized": True,
            "model_name": self.config.model_name,
            "vocab_size": self.tokenizer.vocab_size,
            "max_length": self.config.max_length,
            "padding": self.config.padding,
            "truncation": self.config.truncation
        }
    
    def preview_tokenization(self, texts: List[str], n_examples: int = 3) -> None:
        """
        Preview tokenization results for debugging.
        
        Args:
            texts: List of texts to preview
            n_examples: Number of examples to show
        """
        if not texts:
            self.logger.info("No texts to preview")
            return
        
        # Tokenize texts
        tokenized = self.tokenize_texts(texts)
        
        # Show preview
        self.logger.info(f"\nTokenization Preview (showing first {n_examples} examples):")
        
        for i in range(min(n_examples, len(texts))):
            self.logger.info(f"\nExample {i+1}:")
            self.logger.info(f"Original text: {texts[i][:100]}...")
            self.logger.info(f"Token IDs shape: {tokenized['input_ids'][i].shape}")
            self.logger.info(f"Attention mask shape: {tokenized['attention_mask'][i].shape}")
            
            # Decode first few tokens for preview
            decoded = self.decode_tokens(tokenized['input_ids'][i])
            self.logger.info(f"Decoded text: {decoded[:100]}...")
