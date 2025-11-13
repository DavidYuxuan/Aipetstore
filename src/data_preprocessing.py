"""
Module 1: Data Preprocessing Module
Handles dataset loading, preprocessing, and augmentation for pet breed classification.
"""

import os
import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from typing import Tuple, List, Dict, Optional
import logging
from pathlib import Path
import random
from sklearn.model_selection import train_test_split

logger = logging.getLogger("Aipetstore.DataPreprocessing")


class DataPreprocessor:
    """
    Data preprocessing for Oxford IIIT Pet Dataset.
    Handles data loading, organization, and standardization.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize data preprocessor.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.data_dir = config['dataset']['data_dir']
        self.image_size = config['model']['image_size']
        self.train_split = config['dataset']['train_split']
        self.num_classes = config['dataset']['num_classes']
        
        # Create directories
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(os.path.join(self.data_dir, 'train'), exist_ok=True)
        os.makedirs(os.path.join(self.data_dir, 'test'), exist_ok=True)
        
        logger.info(f"DataPreprocessor initialized with image size: {self.image_size}")
    
    def download_dataset(self):
        """
        Download Oxford IIIT Pet Dataset.
        Uses torchvision or manual download if needed.
        """
        try:
            from torchvision.datasets import OxfordIIITPet
            
            logger.info("Downloading Oxford IIIT Pet Dataset...")
            
            # Download train and test splits
            train_dataset = OxfordIIITPet(
                root=self.data_dir,
                split='trainval',
                download=True
            )
            
            test_dataset = OxfordIIITPet(
                root=self.data_dir,
                split='test',
                download=True
            )
            
            logger.info(f"Dataset downloaded successfully!")
            logger.info(f"Train samples: {len(train_dataset)}")
            logger.info(f"Test samples: {len(test_dataset)}")
            
            return train_dataset, test_dataset
            
        except Exception as e:
            logger.error(f"Error downloading dataset: {e}")
            logger.info("Please manually download from: https://www.robots.ox.ac.uk/~vgg/data/pets/")
            raise
    
    def organize_dataset(self, image_dir: str, annotation_file: Optional[str] = None):
        """
        Organize custom dataset into train/test splits.
        
        Args:
            image_dir: Directory containing images
            annotation_file: Optional annotation file with labels
        """
        logger.info(f"Organizing dataset from {image_dir}")
        
        # Get all image files
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
            image_files.extend(Path(image_dir).glob(ext))
        
        # Split into train/test
        train_files, test_files = train_test_split(
            image_files,
            train_size=self.train_split,
            random_state=42
        )
        
        logger.info(f"Train set: {len(train_files)} images")
        logger.info(f"Test set: {len(test_files)} images")
        
        return train_files, test_files
    
    def preprocess_image(self, image_path: str, augment: bool = False) -> Tuple[torch.Tensor, Image.Image]:
        """
        Preprocess a single image for model input.
        
        Args:
            image_path: Path to image file
            augment: Whether to apply data augmentation
            
        Returns:
            Preprocessed image tensor and PIL image
        """
        try:
            # Load image
            image = Image.open(image_path).convert('RGB')
            
            # Get transforms
            if augment:
                transform = self._get_train_transforms()
            else:
                transform = self._get_eval_transforms()
            
            # Apply transforms
            tensor = transform(image)
            
            return tensor, image
            
        except Exception as e:
            logger.error(f"Error preprocessing image {image_path}: {e}")
            raise
    
    def _get_train_transforms(self) -> transforms.Compose:
        """Get training transforms with augmentation."""
        aug_config = self.config['dataset']['augmentation']
        
        transform_list = [
            transforms.Resize((self.image_size, self.image_size)),
        ]
        
        # Add augmentations if enabled
        if aug_config['enabled']:
            if aug_config['random_crop']:
                transform_list.append(transforms.RandomResizedCrop(
                    self.image_size, scale=(0.8, 1.0)
                ))
            
            if aug_config['horizontal_flip']:
                transform_list.append(transforms.RandomHorizontalFlip(p=0.5))
            
            if aug_config['brightness_range']:
                brightness_range = aug_config['brightness_range']
                transform_list.append(transforms.ColorJitter(
                    brightness=(brightness_range[0], brightness_range[1]),
                    contrast=(0.9, 1.1),
                    saturation=(0.9, 1.1)
                ))
        
        # Standard normalization
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        return transforms.Compose(transform_list)
    
    def _get_eval_transforms(self) -> transforms.Compose:
        """Get evaluation transforms without augmentation."""
        return transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def apply_gaussian_blur(self, image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """Apply Gaussian blur to image."""
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    
    def create_dataloaders(
        self,
        train_dataset: Dataset,
        test_dataset: Dataset,
        batch_size: Optional[int] = None
    ) -> Tuple[DataLoader, DataLoader]:
        """
        Create train and test dataloaders.
        
        Args:
            train_dataset: Training dataset
            test_dataset: Test dataset
            batch_size: Batch size (uses config if not provided)
            
        Returns:
            Train and test dataloaders
        """
        if batch_size is None:
            batch_size = self.config['training']['batch_size']
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,  # Set to 0 for Windows compatibility
            pin_memory=True if torch.cuda.is_available() else False,
            collate_fn=PetDataset.collate_fn  # Use custom collate function
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,  # Set to 0 for Windows compatibility
            pin_memory=True if torch.cuda.is_available() else False,
            collate_fn=PetDataset.collate_fn  # Use custom collate function
        )
        
        logger.info(f"Created dataloaders with batch size: {batch_size}")
        
        return train_loader, test_loader


class PetDataset(Dataset):
    """
    Custom dataset for pet breed classification.
    Compatible with Qwen3-VL multimodal input format.
    """
    
    def __init__(
        self,
        image_paths: List[str],
        labels: List[int],
        breed_names: List[str],
        config: Dict,
        is_train: bool = True
    ):
        """
        Initialize pet dataset.
        
        Args:
            image_paths: List of image file paths
            labels: List of integer labels
            breed_names: List of breed names
            config: Configuration dictionary
            is_train: Whether this is training data
        """
        self.image_paths = image_paths
        self.labels = labels
        self.breed_names = breed_names
        self.config = config
        self.is_train = is_train
        
        # Get preprocessor for transforms
        self.preprocessor = DataPreprocessor(config)
        
        # Prompt template for multimodal input
        self.prompt_template = config['model']['prompt_template']
        
        logger.info(f"PetDataset created with {len(self.image_paths)} samples")
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Dict:
        """
        Get a single sample.
        
        Returns:
            Dictionary containing:
                - image: Preprocessed image tensor
                - label: Integer label
                - breed_name: String breed name
                - text_prompt: Text prompt for multimodal model
                - image_path: Original image path
        """
        image_path = self.image_paths[idx]
        label = self.labels[idx]
        breed_name = self.breed_names[label]
        
        # Preprocess image
        try:
            image_tensor, _ = self.preprocessor.preprocess_image(
                image_path,
                augment=self.is_train
            )
        except Exception as e:
            logger.error(f"Error loading image {image_path}: {e}")
            # Return a blank image in case of error
            image_tensor = torch.zeros(3, self.config['model']['image_size'], 
                                       self.config['model']['image_size'])
        
        # Create text prompt
        text_prompt = f"{self.prompt_template}"
        
        # Convert Path to string to avoid collate issues
        image_path_str = str(image_path) if not isinstance(image_path, str) else image_path
        
        return {
            'image': image_tensor,
            'label': torch.tensor(label, dtype=torch.long),
            'breed_name': breed_name,
            'text_prompt': text_prompt,
            'image_path': image_path_str
        }
    
    @staticmethod
    def collate_fn(batch: List[Dict]) -> Dict:
        """
        Custom collate function for batching.
        
        Args:
            batch: List of samples
            
        Returns:
            Batched dictionary
        """
        images = torch.stack([item['image'] for item in batch])
        labels = torch.stack([item['label'] for item in batch])
        breed_names = [item['breed_name'] for item in batch]
        text_prompts = [item['text_prompt'] for item in batch]
        image_paths = [item['image_path'] for item in batch]
        
        return {
            'images': images,
            'labels': labels,
            'breed_names': breed_names,
            'text_prompts': text_prompts,
            'image_paths': image_paths
        }


def prepare_oxford_pet_data(config: Dict) -> Tuple[PetDataset, PetDataset]:
    """
    Prepare Oxford IIIT Pet Dataset for training.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Train and test PetDataset objects
    """
    from torchvision.datasets import OxfordIIITPet
    from src.utils import get_pet_breeds
    
    logger.info("Preparing Oxford IIIT Pet Dataset...")
    
    data_dir = config['dataset']['data_dir']
    
    # Download dataset
    try:
        train_data = OxfordIIITPet(root=data_dir, split='trainval', download=True)
        test_data = OxfordIIITPet(root=data_dir, split='test', download=True)
    except:
        logger.warning("Could not download automatically. Please download manually.")
        return None, None
    
    # Extract paths and labels
    train_paths = [train_data._images[i] for i in range(len(train_data))]
    train_labels = [train_data._labels[i] for i in range(len(train_data))]
    
    test_paths = [test_data._images[i] for i in range(len(test_data))]
    test_labels = [test_data._labels[i] for i in range(len(test_data))]
    
    # Get breed names
    breed_names = get_pet_breeds()
    
    # Create datasets
    train_dataset = PetDataset(
        image_paths=train_paths,
        labels=train_labels,
        breed_names=breed_names,
        config=config,
        is_train=True
    )
    
    test_dataset = PetDataset(
        image_paths=test_paths,
        labels=test_labels,
        breed_names=breed_names,
        config=config,
        is_train=False
    )
    
    logger.info(f"Dataset prepared: {len(train_dataset)} train, {len(test_dataset)} test")
    
    return train_dataset, test_dataset

