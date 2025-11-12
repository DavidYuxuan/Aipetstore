"""
Module 2: Qwen Model Adaptation Module
Adapts Qwen3-VL for pet breed classification task.
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoProcessor, AutoTokenizer
from typing import Dict, Optional, Tuple
import logging
import os

logger = logging.getLogger("Aipetstore.ModelAdapter")


class QwenModelAdapter(nn.Module):
    """
    Adapter for Qwen3-VL model for pet breed classification.
    Combines image feature extraction with breed classification head.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize Qwen model adapter.
        
        Args:
            config: Configuration dictionary
        """
        super().__init__()
        
        self.config = config
        self.model_name = config['model']['name']
        self.num_classes = config['dataset']['num_classes']
        self.device = config['model']['device']
        self.model_dir = config['model']['model_dir']
        
        logger.info(f"Initializing Qwen model: {self.model_name}")
        
        # Create model directory
        os.makedirs(self.model_dir, exist_ok=True)
        
        # Load base model and processor
        self._load_base_model()
        
        # Get feature dimension from base model
        self.feature_dim = self._get_feature_dimension()
        
        # Create classification head
        self.classification_head = self._build_classification_head()
        
        # Freeze base model parameters (optional, can fine-tune later)
        self.freeze_base = False
        
        logger.info(f"Model adapter initialized with {self.num_classes} output classes")
    
    def _load_base_model(self):
        """Load Qwen3-VL base model and processor."""
        try:
            # Try to load from ModelScope or HuggingFace
            logger.info("Loading Qwen3-VL model...")
            
            # Option 1: Try loading from local cache or ModelScope
            try:
                from modelscope import AutoModel as MSAutoModel
                from modelscope import AutoTokenizer as MSAutoTokenizer
                
                self.base_model = MSAutoModel.from_pretrained(
                    self.model_name,
                    trust_remote_code=True,
                    cache_dir=self.model_dir
                )
                self.tokenizer = MSAutoTokenizer.from_pretrained(
                    self.model_name,
                    trust_remote_code=True,
                    cache_dir=self.model_dir
                )
                logger.info("Model loaded from ModelScope")
                
            except Exception as e1:
                logger.warning(f"ModelScope loading failed: {e1}")
                logger.info("Trying HuggingFace transformers...")
                
                # Option 2: Try loading from HuggingFace
                self.base_model = AutoModel.from_pretrained(
                    self.model_name,
                    trust_remote_code=True,
                    cache_dir=self.model_dir
                )
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    trust_remote_code=True,
                    cache_dir=self.model_dir
                )
                logger.info("Model loaded from HuggingFace")
            
            # Load processor for image handling
            try:
                self.processor = AutoProcessor.from_pretrained(
                    self.model_name,
                    trust_remote_code=True,
                    cache_dir=self.model_dir
                )
            except:
                logger.warning("Could not load processor, will use basic preprocessing")
                self.processor = None
            
            # Move model to device
            if torch.cuda.is_available() and self.device == 'cuda':
                self.base_model = self.base_model.to(self.device)
                logger.info(f"Model moved to {self.device}")
            else:
                self.device = 'cpu'
                logger.info("Using CPU for inference")
            
        except Exception as e:
            logger.error(f"Error loading Qwen model: {e}")
            logger.info("Creating a mock model for demonstration...")
            self._create_mock_model()
    
    def _create_mock_model(self):
        """Create a mock model for testing when Qwen is not available."""
        logger.warning("Creating mock ResNet-based model for demonstration")
        
        from torchvision.models import resnet50, ResNet50_Weights
        
        # Use ResNet50 as a substitute
        self.base_model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        
        # Remove the final FC layer
        self.base_model.fc = nn.Identity()
        
        self.tokenizer = None
        self.processor = None
        
        if torch.cuda.is_available() and self.device == 'cuda':
            self.base_model = self.base_model.to(self.device)
    
    def _get_feature_dimension(self) -> int:
        """
        Determine the feature dimension of the base model.
        
        Returns:
            Feature dimension size
        """
        # Create dummy input to determine output dimension
        dummy_input = torch.randn(1, 3, self.config['model']['image_size'], 
                                  self.config['model']['image_size'])
        
        if torch.cuda.is_available() and self.device == 'cuda':
            dummy_input = dummy_input.to(self.device)
        
        self.base_model.eval()
        with torch.no_grad():
            try:
                # Try Qwen-style forward
                features = self.base_model(dummy_input)
                
                # Handle different output types
                if isinstance(features, torch.Tensor):
                    feature_dim = features.shape[-1]
                elif hasattr(features, 'last_hidden_state'):
                    feature_dim = features.last_hidden_state.shape[-1]
                elif hasattr(features, 'pooler_output'):
                    feature_dim = features.pooler_output.shape[-1]
                else:
                    # Default dimension
                    feature_dim = 2048
                    
            except Exception as e:
                logger.warning(f"Could not determine feature dimension: {e}")
                feature_dim = 2048  # Default for ResNet50
        
        logger.info(f"Feature dimension: {feature_dim}")
        return feature_dim
    
    def _build_classification_head(self) -> nn.Module:
        """
        Build classification head for breed classification.
        
        Returns:
            Classification head module
        """
        classification_head = nn.Sequential(
            nn.Linear(self.feature_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, self.num_classes)
        )
        
        # Initialize weights
        for m in classification_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        
        if torch.cuda.is_available() and self.device == 'cuda':
            classification_head = classification_head.to(self.device)
        
        return classification_head
    
    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extract features from images using base model.
        
        Args:
            images: Batch of images [B, C, H, W]
            
        Returns:
            Feature tensor [B, feature_dim]
        """
        # Move images to device
        if images.device != self.device:
            images = images.to(self.device)
        
        # Extract features
        try:
            with torch.set_grad_enabled(not self.freeze_base):
                outputs = self.base_model(images)
                
                # Handle different output formats
                if isinstance(outputs, torch.Tensor):
                    features = outputs
                elif hasattr(outputs, 'last_hidden_state'):
                    # For transformer models, pool the sequence
                    features = outputs.last_hidden_state.mean(dim=1)
                elif hasattr(outputs, 'pooler_output'):
                    features = outputs.pooler_output
                else:
                    raise ValueError("Unknown output format from base model")
                
                # Ensure 2D tensor [B, D]
                if features.dim() > 2:
                    features = features.view(features.size(0), -1)
                
                return features
                
        except Exception as e:
            logger.error(f"Error extracting features: {e}")
            raise
    
    def forward(self, images: torch.Tensor, text_prompts: Optional[list] = None) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            images: Batch of images [B, C, H, W]
            text_prompts: Optional text prompts for multimodal input
            
        Returns:
            Logits tensor [B, num_classes]
        """
        # Extract features
        features = self.extract_features(images)
        
        # Classification
        logits = self.classification_head(features)
        
        return logits
    
    def predict(self, images: torch.Tensor, return_probs: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Make predictions on images.
        
        Args:
            images: Batch of images
            return_probs: Whether to return probabilities (vs logits)
            
        Returns:
            Predicted class indices and probabilities/logits
        """
        self.eval()
        
        with torch.no_grad():
            logits = self.forward(images)
            
            if return_probs:
                probs = torch.softmax(logits, dim=1)
                predicted_classes = torch.argmax(probs, dim=1)
                return predicted_classes, probs
            else:
                predicted_classes = torch.argmax(logits, dim=1)
                return predicted_classes, logits
    
    def freeze_base_model(self):
        """Freeze base model parameters for feature extraction only."""
        self.freeze_base = True
        for param in self.base_model.parameters():
            param.requires_grad = False
        logger.info("Base model frozen")
    
    def unfreeze_base_model(self):
        """Unfreeze base model parameters for fine-tuning."""
        self.freeze_base = False
        for param in self.base_model.parameters():
            param.requires_grad = True
        logger.info("Base model unfrozen")
    
    def get_trainable_parameters(self):
        """Get list of trainable parameters."""
        return [p for p in self.parameters() if p.requires_grad]
    
    def count_parameters(self) -> Dict[str, int]:
        """
        Count model parameters.
        
        Returns:
            Dictionary with parameter counts
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'total': total_params,
            'trainable': trainable_params,
            'frozen': total_params - trainable_params
        }


class QwenVLProcessor:
    """
    Processor for Qwen-VL multimodal inputs.
    Handles image and text prompt formatting.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize processor.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.prompt_template = config['model']['prompt_template']
    
    def prepare_input(
        self,
        images: torch.Tensor,
        text_prompts: Optional[list] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Prepare multimodal input for Qwen model.
        
        Args:
            images: Batch of image tensors
            text_prompts: List of text prompts
            
        Returns:
            Dictionary of model inputs
        """
        batch_size = images.size(0)
        
        # Use default prompt if not provided
        if text_prompts is None:
            text_prompts = [self.prompt_template] * batch_size
        
        return {
            'images': images,
            'text_prompts': text_prompts
        }
    
    def format_output(
        self,
        predictions: torch.Tensor,
        probabilities: torch.Tensor,
        breed_names: list
    ) -> list:
        """
        Format model output into readable results.
        
        Args:
            predictions: Predicted class indices
            probabilities: Class probabilities
            breed_names: List of breed names
            
        Returns:
            List of result dictionaries
        """
        results = []
        
        for i in range(len(predictions)):
            pred_idx = predictions[i].item()
            confidence = probabilities[i][pred_idx].item()
            
            result = {
                'breed_name': breed_names[pred_idx],
                'confidence': round(confidence, 4),
                'class_id': pred_idx
            }
            
            results.append(result)
        
        return results

