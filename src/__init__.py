"""
Reclamation Slur Detection Package

A modular implementation for detecting reclaimed slurs in multilingual text (English, Spanish, Italian).
Combines BERT embeddings with engineered linguistic features using a fusion architecture.

Modules:
    - config: Configuration parameters and hyperparameters
    - feature_extractor: Feature engineering pipeline
    - fusion_model: BERT + features fusion model architecture
    - data_utils: Data loading and augmentation utilities
    - orchestrator: Complete training and inference pipeline
"""

__version__ = "1.0.0"
__author__ = "Research Team"

from . import config
from . import feature_extractor
from . import fusion_model
from . import data_utils
from . import orchestrator

__all__ = [
    'config',
    'feature_extractor',
    'fusion_model',
    'data_utils',
    'orchestrator',
]
