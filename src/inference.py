"""
Module 4: Inference Deployment Module
Handles inference for local images and real-time camera capture.
"""

import torch
import torch.nn as nn
import cv2
import numpy as np
from PIL import Image
import time
from typing import Dict, List, Optional, Union, Tuple
import logging
import os
from pathlib import Path

from src.utils import get_pet_breeds, format_breed_name

logger = logging.getLogger("Aipetstore.Inference")


class InferenceEngine:
    """
    Inference engine for pet breed classification.
    Supports local image and real-time camera inference.
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: Dict,
        model_path: Optional[str] = None
    ):
        """
        Initialize inference engine.
        
        Args:
            model: Model for inference
            config: Configuration dictionary
            model_path: Optional path to load model weights
        """
        self.model = model
        self.config = config
        self.device = config['model']['device']
        
        # Get breed names
        self.breed_names = get_pet_breeds()
        
        # Confidence threshold
        self.confidence_threshold = config['inference']['confidence_threshold']
        
        # Load model if path provided
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        
        # Set model to eval mode
        self.model.eval()
        
        # Setup preprocessing
        self._setup_preprocessing()
        
        logger.info("InferenceEngine initialized")
    
    def load_model(self, model_path: str):
        """
        Load model weights from checkpoint.
        
        Args:
            model_path: Path to model checkpoint
        """
        logger.info(f"Loading model from {model_path}")
        
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def _setup_preprocessing(self):
        """Setup preprocessing transforms."""
        from torchvision import transforms
        
        self.transform = transforms.Compose([
            transforms.Resize((self.config['model']['image_size'], 
                             self.config['model']['image_size'])),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def preprocess_image(self, image: Union[str, np.ndarray, Image.Image]) -> torch.Tensor:
        """
        Preprocess image for inference.
        
        Args:
            image: Image path, numpy array, or PIL Image
            
        Returns:
            Preprocessed image tensor
        """
        # Load image if path provided
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert('RGB')
        elif isinstance(image, np.ndarray):
            # Convert from BGR (OpenCV) to RGB
            if len(image.shape) == 3 and image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(image)
        
        # Apply transforms
        tensor = self.transform(image)
        
        # Add batch dimension
        tensor = tensor.unsqueeze(0)
        
        return tensor
    
    def predict(
        self,
        image: Union[str, np.ndarray, Image.Image],
        return_top_k: int = 1
    ) -> List[Dict]:
        """
        Predict breed for a single image.
        
        Args:
            image: Image path, numpy array, or PIL Image
            return_top_k: Number of top predictions to return
            
        Returns:
            List of prediction dictionaries with breed, confidence
        """
        # Preprocess
        tensor = self.preprocess_image(image)
        tensor = tensor.to(self.device)
        
        # Inference
        start_time = time.time()
        
        with torch.no_grad():
            logits = self.model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0]
        
        inference_time = time.time() - start_time
        
        # Get top-k predictions
        top_k_probs, top_k_indices = torch.topk(probabilities, return_top_k)
        
        # Format results
        results = []
        for i in range(return_top_k):
            idx = top_k_indices[i].item()
            prob = top_k_probs[i].item()
            
            result = {
                'breed_name': format_breed_name(self.breed_names[idx]),
                'confidence': round(prob, 4),
                'class_id': idx,
                'inference_time': round(inference_time, 4)
            }
            
            results.append(result)
        
        return results
    
    def predict_batch(
        self,
        images: List[Union[str, np.ndarray, Image.Image]],
        return_top_k: int = 1
    ) -> List[List[Dict]]:
        """
        Predict breeds for a batch of images.
        
        Args:
            images: List of images
            return_top_k: Number of top predictions per image
            
        Returns:
            List of prediction lists
        """
        results = []
        
        for image in images:
            result = self.predict(image, return_top_k)
            results.append(result)
        
        return results
    
    def predict_from_directory(
        self,
        directory: str,
        extensions: List[str] = ['.jpg', '.jpeg', '.png'],
        save_results: bool = True
    ) -> List[Dict]:
        """
        Predict breeds for all images in a directory.
        
        Args:
            directory: Directory containing images
            extensions: List of valid image extensions
            save_results: Whether to save results to file
            
        Returns:
            List of results for all images
        """
        logger.info(f"Processing images from {directory}")
        
        # Get all image files
        image_files = []
        for ext in extensions:
            image_files.extend(Path(directory).glob(f"*{ext}"))
            image_files.extend(Path(directory).glob(f"*{ext.upper()}"))
        
        logger.info(f"Found {len(image_files)} images")
        
        # Process each image
        all_results = []
        
        for image_path in image_files:
            try:
                results = self.predict(str(image_path), return_top_k=3)
                
                result_dict = {
                    'image_path': str(image_path),
                    'predictions': results
                }
                
                all_results.append(result_dict)
                
                logger.info(f"{image_path.name}: {results[0]['breed_name']} ({results[0]['confidence']:.2%})")
                
            except Exception as e:
                logger.error(f"Error processing {image_path}: {e}")
        
        # Save results if requested
        if save_results:
            self._save_results(all_results, directory)
        
        return all_results
    
    def _save_results(self, results: List[Dict], output_dir: str):
        """Save results to JSON file."""
        import json
        from datetime import datetime
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = os.path.join(output_dir, f"predictions_{timestamp}.json")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Results saved to {output_file}")


class RealTimeInference:
    """
    Real-time inference from camera feed.
    Compatible with Raspberry Pi camera and USB cameras.
    """
    
    def __init__(
        self,
        inference_engine: InferenceEngine,
        camera_id: int = 0,
        display_fps: bool = True
    ):
        """
        Initialize real-time inference.
        
        Args:
            inference_engine: InferenceEngine instance
            camera_id: Camera device ID (0 for default)
            display_fps: Whether to display FPS on screen
        """
        self.engine = inference_engine
        self.camera_id = camera_id
        self.display_fps = display_fps
        
        # Initialize camera
        self.cap = None
        
        logger.info(f"RealTimeInference initialized with camera {camera_id}")
    
    def start_camera(self) -> bool:
        """
        Start camera capture.
        
        Returns:
            True if camera started successfully
        """
        logger.info("Starting camera...")
        
        self.cap = cv2.VideoCapture(self.camera_id)
        
        if not self.cap.isOpened():
            logger.error("Failed to open camera")
            return False
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        logger.info("Camera started successfully")
        return True
    
    def stop_camera(self):
        """Stop camera capture."""
        if self.cap is not None:
            self.cap.release()
            cv2.destroyAllWindows()
            logger.info("Camera stopped")
    
    def run(self, display_window: bool = True, save_video: bool = False):
        """
        Run real-time inference on camera feed.
        
        Args:
            display_window: Whether to display video window
            save_video: Whether to save output video
        """
        if not self.start_camera():
            return
        
        # Setup video writer if saving
        video_writer = None
        if save_video:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(
                'output.mp4',
                fourcc,
                20.0,
                (640, 480)
            )
        
        logger.info("Starting real-time inference (Press 'q' to quit)")
        
        fps_counter = []
        
        try:
            while True:
                # Capture frame
                ret, frame = self.cap.read()
                
                if not ret:
                    logger.error("Failed to capture frame")
                    break
                
                # Start timing
                start_time = time.time()
                
                # Predict
                results = self.engine.predict(frame, return_top_k=3)
                
                # Calculate FPS
                inference_time = time.time() - start_time
                fps = 1.0 / inference_time if inference_time > 0 else 0
                fps_counter.append(fps)
                
                # Display results on frame
                frame = self._draw_results(frame, results, fps)
                
                # Display window
                if display_window:
                    cv2.imshow('Pet Breed Classification', frame)
                
                # Save video
                if video_writer is not None:
                    video_writer.write(frame)
                
                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        
        finally:
            # Cleanup
            self.stop_camera()
            
            if video_writer is not None:
                video_writer.release()
            
            # Log statistics
            if fps_counter:
                avg_fps = np.mean(fps_counter)
                logger.info(f"Average FPS: {avg_fps:.2f}")
    
    def _draw_results(
        self,
        frame: np.ndarray,
        results: List[Dict],
        fps: float
    ) -> np.ndarray:
        """
        Draw prediction results on frame.
        
        Args:
            frame: Video frame
            results: Prediction results
            fps: Current FPS
            
        Returns:
            Frame with results drawn
        """
        height, width = frame.shape[:2]
        
        # Draw top prediction
        top_result = results[0]
        breed = top_result['breed_name']
        confidence = top_result['confidence']
        
        # Background for text
        cv2.rectangle(frame, (10, 10), (width - 10, 120), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (width - 10, 120), (255, 255, 255), 2)
        
        # Breed name
        cv2.putText(
            frame,
            f"Breed: {breed}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )
        
        # Confidence
        cv2.putText(
            frame,
            f"Confidence: {confidence:.2%}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )
        
        # FPS
        if self.display_fps:
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )
        
        # Draw top 3 predictions
        y_offset = 140
        for i, result in enumerate(results[:3], 1):
            text = f"{i}. {result['breed_name']}: {result['confidence']:.2%}"
            cv2.putText(
                frame,
                text,
                (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1
            )
            y_offset += 25
        
        return frame
    
    def capture_and_predict(self) -> Optional[Dict]:
        """
        Capture a single frame and make prediction.
        
        Returns:
            Prediction result dictionary
        """
        if self.cap is None or not self.cap.isOpened():
            if not self.start_camera():
                return None
        
        # Capture frame
        ret, frame = self.cap.read()
        
        if not ret:
            logger.error("Failed to capture frame")
            return None
        
        # Predict
        results = self.engine.predict(frame)
        
        return results[0]


class ModelDeployer:
    """
    Model deployment utilities for edge devices.
    Exports models in various formats for Raspberry Pi deployment.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize model deployer.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.output_dir = config['deployment']['model_output_dir']
        self.export_format = config['deployment']['export_format']
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        logger.info("ModelDeployer initialized")
    
    def deploy_model(
        self,
        model: nn.Module,
        model_name: str = "pet_classifier"
    ):
        """
        Deploy model for edge device.
        
        Args:
            model: Model to deploy
            model_name: Name for exported model
        """
        logger.info(f"Deploying model in {self.export_format} format...")
        
        model.eval()
        
        # Create dummy input
        dummy_input = torch.randn(
            1, 3,
            self.config['model']['image_size'],
            self.config['model']['image_size']
        )
        
        # Export based on format
        if self.export_format == 'onnx':
            output_path = os.path.join(self.output_dir, f"{model_name}.onnx")
            self._export_onnx(model, dummy_input, output_path)
            
        elif self.export_format == 'torchscript':
            output_path = os.path.join(self.output_dir, f"{model_name}.pt")
            self._export_torchscript(model, dummy_input, output_path)
            
        elif self.export_format == 'mnn':
            logger.warning("MNN export requires additional tools. Exporting to ONNX first...")
            onnx_path = os.path.join(self.output_dir, f"{model_name}.onnx")
            self._export_onnx(model, dummy_input, onnx_path)
            logger.info(f"Convert ONNX to MNN using: MNNConvert -f ONNX --modelFile {onnx_path}")
        
        else:
            logger.error(f"Unknown export format: {self.export_format}")
    
    def _export_onnx(self, model: nn.Module, dummy_input: torch.Tensor, output_path: str):
        """Export model to ONNX format."""
        from src.training import ModelOptimizer
        
        optimizer = ModelOptimizer(self.config)
        optimizer.export_to_onnx(model, dummy_input, output_path)
    
    def _export_torchscript(self, model: nn.Module, dummy_input: torch.Tensor, output_path: str):
        """Export model to TorchScript format."""
        from src.training import ModelOptimizer
        
        optimizer = ModelOptimizer(self.config)
        optimizer.export_to_torchscript(model, dummy_input, output_path)

