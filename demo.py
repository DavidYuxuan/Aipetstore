"""
Demo Script for Aipetstore Framework
Quick demonstration of the framework capabilities.

Usage:
    python demo.py
"""

import os
import torch
from src.utils import load_config, setup_logging, get_pet_breeds
from src.model_adapter import QwenModelAdapter
from src.inference import InferenceEngine


def main():
    """Run demonstration."""
    print("=" * 80)
    print("Aipetstore Framework - Demo")
    print("=" * 80)
    
    # Load configuration
    config = load_config('config.yaml')
    logger = setup_logging()
    
    # Adjust for demo (use CPU if no GPU available)
    if not torch.cuda.is_available():
        config['model']['device'] = 'cpu'
    
    print(f"\nDevice: {config['model']['device']}")
    print(f"Number of classes: {config['dataset']['num_classes']}")
    
    # Display breed names
    breeds = get_pet_breeds()
    print(f"\nSupported breeds ({len(breeds)}):")
    print("Cat breeds:")
    for breed in breeds[:12]:
        print(f"  - {breed.replace('_', ' ').title()}")
    print("Dog breeds:")
    for breed in breeds[12:]:
        print(f"  - {breed.replace('_', ' ').title()}")
    
    # Create model (for demonstration, won't load full Qwen weights)
    print("\n" + "=" * 80)
    print("Creating Model Architecture")
    print("=" * 80)
    
    model = QwenModelAdapter(config)
    
    # Count parameters
    param_counts = model.count_parameters()
    print(f"\nModel Statistics:")
    print(f"  Total parameters: {param_counts['total']:,}")
    print(f"  Trainable parameters: {param_counts['trainable']:,}")
    print(f"  Frozen parameters: {param_counts['frozen']:,}")
    
    # Test inference engine
    print("\n" + "=" * 80)
    print("Testing Inference Engine")
    print("=" * 80)
    
    inference_engine = InferenceEngine(
        model=model,
        config=config
    )
    
    print("\nInference engine ready!")
    print("\nTo train the model:")
    print("  python train.py --config config.yaml")
    print("\nTo run inference:")
    print("  python inference.py --model models/checkpoints/best_model.pth --image <image_path>")
    print("\nTo run real-time camera inference:")
    print("  python inference.py --model models/checkpoints/best_model.pth --camera")
    
    print("\n" + "=" * 80)
    print("Demo Complete!")
    print("=" * 80)


if __name__ == '__main__':
    main()

