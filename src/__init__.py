"""
Aipetstore - Pet Breed Classification Framework
Based on Qwen3-VL Multimodal Model
"""

__version__ = "1.0.0"
__author__ = "Aipetstore Team"

from .data_preprocessing import DataPreprocessor, PetDataset
from .model_adapter import QwenModelAdapter
from .training import Trainer
from .inference import InferenceEngine

__all__ = [
    "DataPreprocessor",
    "PetDataset",
    "QwenModelAdapter",
    "Trainer",
    "InferenceEngine",
]

