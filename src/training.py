"""
Module 3: Training and Optimization Module
Handles model training, fine-tuning, and optimization.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
import os
import time
from typing import Dict, Optional, Tuple
import logging
from tqdm import tqdm
import numpy as np

from src.utils import AverageMeter, save_model, calculate_metrics

logger = logging.getLogger("Aipetstore.Training")


class Trainer:
    """
    Trainer class for pet breed classification model.
    Handles training loop, validation, and checkpointing.
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: Dict,
        train_loader: DataLoader,
        val_loader: DataLoader,
        breed_names: list
    ):
        """
        Initialize trainer.
        
        Args:
            model: Model to train
            config: Configuration dictionary
            train_loader: Training data loader
            val_loader: Validation data loader
            breed_names: List of breed names
        """
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.breed_names = breed_names
        
        self.device = config['model']['device']
        self.num_epochs = config['training']['num_epochs']
        self.checkpoint_dir = config['model']['checkpoint_dir']
        
        # Create checkpoint directory
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        # Setup optimizer
        self.optimizer = self._setup_optimizer()
        
        # Setup loss function
        self.criterion = self._setup_criterion()
        
        # Setup learning rate scheduler
        self.scheduler = self._setup_scheduler()
        
        # Mixed precision training
        self.use_amp = config['training']['mixed_precision']
        if self.use_amp and torch.cuda.is_available():
            self.scaler = GradScaler('cuda')
        else:
            self.scaler = None
            self.use_amp = False  # Disable AMP if no CUDA
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=config['training']['early_stopping']['patience'],
            min_delta=config['training']['early_stopping']['min_delta']
        )
        
        # Tracking
        self.current_epoch = 0
        self.best_accuracy = 0.0
        self.training_history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
        logger.info("Trainer initialized")
    
    def _setup_optimizer(self) -> optim.Optimizer:
        """Setup optimizer."""
        optimizer_name = self.config['training']['optimizer']
        lr = self.config['training']['learning_rate']
        weight_decay = self.config['training']['weight_decay']
        
        if optimizer_name == 'AdamW':
            optimizer = optim.AdamW(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        elif optimizer_name == 'Adam':
            optimizer = optim.Adam(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        elif optimizer_name == 'SGD':
            optimizer = optim.SGD(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
                momentum=0.9
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
        
        logger.info(f"Optimizer: {optimizer_name}, LR: {lr}")
        return optimizer
    
    def _setup_criterion(self) -> nn.Module:
        """Setup loss function."""
        loss_name = self.config['training']['loss_function']
        
        if loss_name == 'CrossEntropyLoss':
            criterion = nn.CrossEntropyLoss()
        else:
            raise ValueError(f"Unknown loss function: {loss_name}")
        
        return criterion
    
    def _setup_scheduler(self) -> Optional[optim.lr_scheduler._LRScheduler]:
        """Setup learning rate scheduler."""
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.num_epochs,
            eta_min=1e-6
        )
        return scheduler
    
    def train_epoch(self) -> Tuple[float, float]:
        """
        Train for one epoch.
        
        Returns:
            Average loss and accuracy for the epoch
        """
        self.model.train()
        
        loss_meter = AverageMeter()
        acc_meter = AverageMeter()
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}/{self.num_epochs}")
        
        for batch_idx, batch in enumerate(pbar):
            images = batch['images'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward pass with mixed precision
            if self.use_amp:
                with autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                
                # Backward pass
                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
            
            # Calculate accuracy
            predictions = torch.argmax(outputs, dim=1)
            metrics = calculate_metrics(predictions, labels)
            
            # Update meters
            loss_meter.update(loss.item(), images.size(0))
            acc_meter.update(metrics['accuracy'], images.size(0))
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss_meter.avg:.4f}",
                'acc': f"{acc_meter.avg:.4f}"
            })
        
        return loss_meter.avg, acc_meter.avg
    
    def validate(self) -> Tuple[float, float]:
        """
        Validate the model.
        
        Returns:
            Average validation loss and accuracy
        """
        self.model.eval()
        
        loss_meter = AverageMeter()
        acc_meter = AverageMeter()
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validating"):
                images = batch['images'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                # Calculate accuracy
                predictions = torch.argmax(outputs, dim=1)
                metrics = calculate_metrics(predictions, labels)
                
                # Update meters
                loss_meter.update(loss.item(), images.size(0))
                acc_meter.update(metrics['accuracy'], images.size(0))
        
        return loss_meter.avg, acc_meter.avg
    
    def train(self):
        """Main training loop."""
        logger.info("Starting training...")
        logger.info(f"Total epochs: {self.num_epochs}")
        logger.info(f"Train batches: {len(self.train_loader)}")
        logger.info(f"Val batches: {len(self.val_loader)}")
        
        for epoch in range(self.num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Validate
            val_loss, val_acc = self.validate()
            
            # Update learning rate
            if self.scheduler:
                self.scheduler.step()
            
            # Log results
            logger.info(
                f"Epoch {epoch + 1}/{self.num_epochs} - "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
            )
            
            # Update history
            self.training_history['train_loss'].append(train_loss)
            self.training_history['train_acc'].append(train_acc)
            self.training_history['val_loss'].append(val_loss)
            self.training_history['val_acc'].append(val_acc)
            
            # Save best model
            if val_acc > self.best_accuracy:
                self.best_accuracy = val_acc
                self.save_checkpoint(is_best=True)
                logger.info(f"New best model saved with accuracy: {val_acc:.4f}")
            
            # Save regular checkpoint
            if (epoch + 1) % self.config['logging']['save_frequency'] == 0:
                self.save_checkpoint(is_best=False)
            
            # Early stopping
            if self.config['training']['early_stopping']['enabled']:
                self.early_stopping(val_loss)
                if self.early_stopping.should_stop:
                    logger.info(f"Early stopping triggered at epoch {epoch + 1}")
                    break
        
        logger.info("Training completed!")
        logger.info(f"Best validation accuracy: {self.best_accuracy:.4f}")
        
        return self.training_history
    
    def save_checkpoint(self, is_best: bool = False):
        """
        Save model checkpoint.
        
        Args:
            is_best: Whether this is the best model
        """
        checkpoint_name = "best_model.pth" if is_best else f"checkpoint_epoch_{self.current_epoch + 1}.pth"
        checkpoint_path = os.path.join(self.checkpoint_dir, checkpoint_name)
        
        save_model(
            model=self.model,
            save_path=checkpoint_path,
            optimizer=self.optimizer,
            epoch=self.current_epoch + 1,
            metrics={
                'best_accuracy': self.best_accuracy,
                'train_loss': self.training_history['train_loss'][-1],
                'train_acc': self.training_history['train_acc'][-1],
                'val_loss': self.training_history['val_loss'][-1],
                'val_acc': self.training_history['val_acc'][-1]
            }
        )
        
        logger.info(f"Checkpoint saved: {checkpoint_path}")


class EarlyStopping:
    """Early stopping to stop training when validation loss doesn't improve."""
    
    def __init__(self, patience: int = 3, min_delta: float = 0.0):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.should_stop = False
    
    def __call__(self, val_loss: float):
        """
        Check if training should stop.
        
        Args:
            val_loss: Current validation loss
        """
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0


class ModelOptimizer:
    """
    Model optimization for edge deployment.
    Handles quantization and pruning.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize model optimizer.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.quantization_config = config['optimization']['quantization']
        self.pruning_config = config['optimization']['pruning']
        
        logger.info("ModelOptimizer initialized")
    
    def quantize_model(self, model: nn.Module) -> nn.Module:
        """
        Quantize model to INT8 for efficient inference.
        
        Args:
            model: Model to quantize
            
        Returns:
            Quantized model
        """
        if not self.quantization_config['enabled']:
            logger.info("Quantization disabled")
            return model
        
        logger.info("Quantizing model to INT8...")
        
        try:
            # Dynamic quantization (works for most models)
            quantized_model = torch.quantization.quantize_dynamic(
                model,
                {nn.Linear},
                dtype=torch.qint8
            )
            
            logger.info("Model quantized successfully")
            return quantized_model
            
        except Exception as e:
            logger.error(f"Error quantizing model: {e}")
            logger.warning("Returning original model")
            return model
    
    def prune_model(self, model: nn.Module) -> nn.Module:
        """
        Prune model to reduce parameters.
        
        Args:
            model: Model to prune
            
        Returns:
            Pruned model
        """
        if not self.pruning_config['enabled']:
            logger.info("Pruning disabled")
            return model
        
        logger.info(f"Pruning model with sparsity: {self.pruning_config['sparsity']}")
        
        try:
            import torch.nn.utils.prune as prune
            
            # Prune linear layers
            for name, module in model.named_modules():
                if isinstance(module, nn.Linear):
                    prune.l1_unstructured(
                        module,
                        name='weight',
                        amount=self.pruning_config['sparsity']
                    )
                    prune.remove(module, 'weight')
            
            logger.info("Model pruned successfully")
            return model
            
        except Exception as e:
            logger.error(f"Error pruning model: {e}")
            logger.warning("Returning original model")
            return model
    
    def optimize_model(self, model: nn.Module) -> nn.Module:
        """
        Apply all optimization techniques.
        
        Args:
            model: Model to optimize
            
        Returns:
            Optimized model
        """
        logger.info("Optimizing model for edge deployment...")
        
        # Prune first
        model = self.prune_model(model)
        
        # Then quantize
        model = self.quantize_model(model)
        
        logger.info("Model optimization completed")
        return model
    
    def export_to_onnx(
        self,
        model: nn.Module,
        dummy_input: torch.Tensor,
        output_path: str
    ):
        """
        Export model to ONNX format.
        
        Args:
            model: Model to export
            dummy_input: Dummy input for tracing
            output_path: Path to save ONNX model
        """
        logger.info(f"Exporting model to ONNX: {output_path}")
        
        try:
            model.eval()
            torch.onnx.export(
                model,
                dummy_input,
                output_path,
                export_params=True,
                opset_version=11,
                do_constant_folding=True,
                input_names=['input'],
                output_names=['output'],
                dynamic_axes={
                    'input': {0: 'batch_size'},
                    'output': {0: 'batch_size'}
                }
            )
            
            logger.info("Model exported to ONNX successfully")
            
        except Exception as e:
            logger.error(f"Error exporting to ONNX: {e}")
    
    def export_to_torchscript(
        self,
        model: nn.Module,
        dummy_input: torch.Tensor,
        output_path: str
    ):
        """
        Export model to TorchScript format.
        
        Args:
            model: Model to export
            dummy_input: Dummy input for tracing
            output_path: Path to save TorchScript model
        """
        logger.info(f"Exporting model to TorchScript: {output_path}")
        
        try:
            model.eval()
            traced_model = torch.jit.trace(model, dummy_input)
            traced_model.save(output_path)
            
            logger.info("Model exported to TorchScript successfully")
            
        except Exception as e:
            logger.error(f"Error exporting to TorchScript: {e}")

