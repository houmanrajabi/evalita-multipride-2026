"""
Configuration file for reclamation slur detection project.
Contains all hyperparameters, model configurations, and paths.
"""

import torch
import random
import numpy as np

# Set random seeds
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# Advanced configuration dictionary
ADVANCED_CONFIG = {
    # Data augmentation
    'oversampling_ratio': 2.0,      
    'top_k_features': 50,           
    'max_length': 256,              

    # Training
    'epochs': 100,                  
    'batch_size': 32,               
    'learning_rate': 2e-5,          
    'weight_decay': 0.05,           
    'warmup_ratio': 0.15,
    'max_grad_norm': 1.0,           

    # Architecture
    'feature_hidden_dim': 128,      
    'fusion_dim': 256,
    'dropout': 0.5,

    # Early stopping
    'early_stop_patience': 7,
    'early_stop_metric': 'f1',
    'min_delta': 0.0005,

    # Loss function
    'use_class_weights': True 
}

# Model configurations per language
MODEL_CONFIGS = {
    'en': {
        'model_name': 'bert-base-uncased',
        'description': 'English BERT'
    },
    'es': {
        'model_name': 'dccuchile/bert-base-spanish-wwm-uncased',
        'description': 'Spanish BERT'
    },
    'it': {
        'model_name': 'dbmdz/bert-base-italian-uncased',
        'description': 'Italian BERT'
    },
    'xlmr': {
        'model_name': 'xlm-roberta-base',
        'description': 'XLM-RoBERTa (Cross-lingual)'
    }
}

# SpaCy large models
SPACY_MODELS = {
    'en': 'en_core_web_lg',
    'es': 'es_core_news_lg',
    'it': 'it_core_news_lg'
}

# Data paths
DATA_PATH = 'data/'

# Print configuration
print("Advanced Configuration:")
print("="*60)
for key, value in ADVANCED_CONFIG.items():
    print(f"  {key:25s}: {value}")
print("\nModel Configurations:")
for lang, config in MODEL_CONFIGS.items():
    print(f"  {lang.upper():4s}: {config['model_name']}")
