"""
Main Training Script for Aipetstore Framework
Trains the pet breed classification model using Qwen3-VL.

Usage:
    python train.py --config config.yaml
"""

import argparse
import torch
import os
import sys

from src.utils import (
    load_config,
    setup_logging,
    set_seed,
    create_directories,
    get_pet_breeds
)
from src.data_preprocessing import DataPreprocessor, prepare_oxford_pet_data
from src.model_adapter import QwenModelAdapter
from src.training import Trainer, ModelOptimizer


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train Pet Breed Classification Model')
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--data-dir',
        type=str,
        default=None,
        help='Override data directory from config'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=None,
        help='Override number of epochs from config'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=None,
        help='Override batch size from config'
    )
    
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume training'
    )
    
    parser.add_argument(
        '--no-cuda',
        action='store_true',
        help='Disable CUDA even if available'
    )
    
    parser.add_argument(
        '--optimize',
        action='store_true',
        help='Optimize model after training (quantization + pruning)'
    )
    
    return parser.parse_args()


def main():
    """Main training function."""
    # Parse arguments
    args = parse_args()
    
    # Load configuration
    print(f"Loading configuration from {args.config}")
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.data_dir:
        config['dataset']['data_dir'] = args.data_dir
    if args.epochs:
        config['training']['num_epochs'] = args.epochs
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    if args.no_cuda:
        config['model']['device'] = 'cpu'
    
    # Setup logging
    logger = setup_logging(
        log_dir=config['logging']['log_dir'],
        level=config['logging']['level']
    )
    
    logger.info("=" * 80)
    logger.info("Aipetstore - Pet Breed Classification Training")
    logger.info("=" * 80)
    
    # Set random seed for reproducibility
    set_seed(42)
    
    # Create necessary directories
    create_directories(config)
    
    # Check device
    device = config['model']['device']
    if device == 'cuda' and not torch.cuda.is_available():
        logger.warning("CUDA not available, using CPU")
        config['model']['device'] = 'cpu'
        device = 'cpu'
    
    logger.info(f"Using device: {device}")
    
    # ========== Data Preparation ==========
    logger.info("\n" + "=" * 80)
    logger.info("Step 1: Data Preparation")
    logger.info("=" * 80)
    
    # Prepare dataset
    train_dataset, test_dataset = prepare_oxford_pet_data(config)
    
    if train_dataset is None or test_dataset is None:
        logger.error("Failed to prepare dataset. Please check data directory.")
        logger.info("You can manually download the Oxford IIIT Pet Dataset from:")
        logger.info("https://www.robots.ox.ac.uk/~vgg/data/pets/")
        sys.exit(1)
    
    # Create data loaders
    preprocessor = DataPreprocessor(config)
    train_loader, val_loader = preprocessor.create_dataloaders(
        train_dataset,
        test_dataset
    )
    
    logger.info(f"Training samples: {len(train_dataset)}")
    logger.info(f"Validation samples: {len(test_dataset)}")
    logger.info(f"Batch size: {config['training']['batch_size']}")
    
    # ========== Model Creation ==========
    logger.info("\n" + "=" * 80)
    logger.info("Step 2: Model Creation")
    logger.info("=" * 80)
    
    # Create model
    model = QwenModelAdapter(config)
    
    # Resume from checkpoint if specified
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
    
    # Log model info
    param_counts = model.count_parameters()
    logger.info(f"Total parameters: {param_counts['total']:,}")
    logger.info(f"Trainable parameters: {param_counts['trainable']:,}")
    
    # ========== Training ==========
    logger.info("\n" + "=" * 80)
    logger.info("Step 3: Training")
    logger.info("=" * 80)
    
    # Get breed names
    breed_names = get_pet_breeds()
    
    # Create trainer
    trainer = Trainer(
        model=model,
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
        breed_names=breed_names
    )
    
    # Train model
    history = trainer.train()
    
    # ========== Model Optimization (Optional) ==========
    if args.optimize:
        logger.info("\n" + "=" * 80)
        logger.info("Step 4: Model Optimization")
        logger.info("=" * 80)
        
        # Load best model
        best_model_path = os.path.join(config['model']['checkpoint_dir'], 'best_model.pth')
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Optimize
        optimizer = ModelOptimizer(config)
        optimized_model = optimizer.optimize_model(model)
        
        # Save optimized model
        optimized_path = os.path.join(
            config['deployment']['model_output_dir'],
            'optimized_model.pth'
        )
        torch.save(optimized_model.state_dict(), optimized_path)
        logger.info(f"Optimized model saved to {optimized_path}")
        
        # Export to different formats
        dummy_input = torch.randn(
            1, 3,
            config['model']['image_size'],
            config['model']['image_size']
        ).to(device)
        
        # Export to ONNX
        onnx_path = os.path.join(
            config['deployment']['model_output_dir'],
            'pet_classifier.onnx'
        )
        optimizer.export_to_onnx(optimized_model, dummy_input, onnx_path)
        
        # Export to TorchScript
        torchscript_path = os.path.join(
            config['deployment']['model_output_dir'],
            'pet_classifier.pt'
        )
        optimizer.export_to_torchscript(optimized_model, dummy_input, torchscript_path)
    
    # ========== Training Complete ==========
    logger.info("\n" + "=" * 80)
    logger.info("Training Complete!")
    logger.info("=" * 80)
    logger.info(f"Best validation accuracy: {trainer.best_accuracy:.4f}")
    logger.info(f"Model saved to: {config['model']['checkpoint_dir']}")
    
    if args.optimize:
        logger.info(f"Optimized models saved to: {config['deployment']['model_output_dir']}")
    
    logger.info("\nTo run inference:")
    logger.info(f"  python inference.py --model {os.path.join(config['model']['checkpoint_dir'], 'best_model.pth')} --image <image_path>")


if __name__ == '__main__':
    main()

