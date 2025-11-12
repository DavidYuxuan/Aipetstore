"""
Main Inference Script for Aipetstore Framework
Runs inference on pet images for breed classification.

Usage:
    # Single image
    python inference.py --model models/checkpoints/best_model.pth --image path/to/image.jpg
    
    # Directory of images
    python inference.py --model models/checkpoints/best_model.pth --directory path/to/images/
    
    # Real-time camera
    python inference.py --model models/checkpoints/best_model.pth --camera
"""

import argparse
import torch
import os
import sys

from src.utils import (
    load_config,
    setup_logging,
    get_pet_breeds
)
from src.model_adapter import QwenModelAdapter
from src.inference import InferenceEngine, RealTimeInference


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Pet Breed Classification Inference')
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to model checkpoint'
    )
    
    # Input options (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    
    input_group.add_argument(
        '--image',
        type=str,
        help='Path to single image'
    )
    
    input_group.add_argument(
        '--directory',
        type=str,
        help='Path to directory containing images'
    )
    
    input_group.add_argument(
        '--camera',
        action='store_true',
        help='Use camera for real-time inference'
    )
    
    # Camera options
    parser.add_argument(
        '--camera-id',
        type=int,
        default=0,
        help='Camera device ID (default: 0)'
    )
    
    parser.add_argument(
        '--no-display',
        action='store_true',
        help='Do not display video window (camera mode only)'
    )
    
    parser.add_argument(
        '--save-video',
        action='store_true',
        help='Save output video (camera mode only)'
    )
    
    # Other options
    parser.add_argument(
        '--top-k',
        type=int,
        default=3,
        help='Number of top predictions to show (default: 3)'
    )
    
    parser.add_argument(
        '--no-cuda',
        action='store_true',
        help='Disable CUDA even if available'
    )
    
    return parser.parse_args()


def main():
    """Main inference function."""
    # Parse arguments
    args = parse_args()
    
    # Load configuration
    print(f"Loading configuration from {args.config}")
    config = load_config(args.config)
    
    # Override device if specified
    if args.no_cuda:
        config['model']['device'] = 'cpu'
    
    # Setup logging
    logger = setup_logging(
        log_dir=config['logging']['log_dir'],
        level=config['logging']['level']
    )
    
    logger.info("=" * 80)
    logger.info("Aipetstore - Pet Breed Classification Inference")
    logger.info("=" * 80)
    
    # Check device
    device = config['model']['device']
    if device == 'cuda' and not torch.cuda.is_available():
        logger.warning("CUDA not available, using CPU")
        config['model']['device'] = 'cpu'
        device = 'cpu'
    
    logger.info(f"Using device: {device}")
    
    # Check model file
    if not os.path.exists(args.model):
        logger.error(f"Model file not found: {args.model}")
        sys.exit(1)
    
    # ========== Model Loading ==========
    logger.info("\n" + "=" * 80)
    logger.info("Loading Model")
    logger.info("=" * 80)
    
    # Create model
    model = QwenModelAdapter(config)
    
    # Create inference engine
    inference_engine = InferenceEngine(
        model=model,
        config=config,
        model_path=args.model
    )
    
    logger.info(f"Model loaded from {args.model}")
    
    # ========== Inference ==========
    logger.info("\n" + "=" * 80)
    logger.info("Running Inference")
    logger.info("=" * 80)
    
    if args.image:
        # Single image inference
        logger.info(f"Processing image: {args.image}")
        
        if not os.path.exists(args.image):
            logger.error(f"Image file not found: {args.image}")
            sys.exit(1)
        
        results = inference_engine.predict(args.image, return_top_k=args.top_k)
        
        # Display results
        print("\n" + "=" * 60)
        print(f"Results for: {args.image}")
        print("=" * 60)
        
        for i, result in enumerate(results, 1):
            print(f"{i}. {result['breed_name']:<30} Confidence: {result['confidence']:.2%}")
        
        print(f"\nInference time: {results[0]['inference_time']:.4f}s")
        print("=" * 60)
    
    elif args.directory:
        # Directory inference
        logger.info(f"Processing directory: {args.directory}")
        
        if not os.path.isdir(args.directory):
            logger.error(f"Directory not found: {args.directory}")
            sys.exit(1)
        
        results = inference_engine.predict_from_directory(
            args.directory,
            save_results=True
        )
        
        print("\n" + "=" * 60)
        print(f"Processed {len(results)} images")
        print("=" * 60)
        
        # Show summary
        if results:
            print("\nTop predictions:")
            for result in results[:10]:  # Show first 10
                image_name = os.path.basename(result['image_path'])
                top_pred = result['predictions'][0]
                print(f"  {image_name:<30} -> {top_pred['breed_name']:<25} ({top_pred['confidence']:.2%})")
            
            if len(results) > 10:
                print(f"  ... and {len(results) - 10} more")
    
    elif args.camera:
        # Real-time camera inference
        logger.info(f"Starting real-time inference with camera {args.camera_id}")
        
        realtime = RealTimeInference(
            inference_engine=inference_engine,
            camera_id=args.camera_id,
            display_fps=True
        )
        
        print("\n" + "=" * 60)
        print("Real-time inference started")
        print("Press 'q' to quit")
        print("=" * 60 + "\n")
        
        realtime.run(
            display_window=not args.no_display,
            save_video=args.save_video
        )
        
        if args.save_video:
            print("\nOutput video saved to: output.mp4")
    
    logger.info("\nInference complete!")


if __name__ == '__main__':
    main()

