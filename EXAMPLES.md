# 📚 Usage Examples

This document provides practical examples for using Aipetstore framework.

## Table of Contents
- [Installation](#installation)
- [Training Examples](#training-examples)
- [Inference Examples](#inference-examples)
- [Real-time Camera Examples](#real-time-camera-examples)
- [Custom Dataset Examples](#custom-dataset-examples)
- [Deployment Examples](#deployment-examples)
- [Advanced Examples](#advanced-examples)

---

## Installation

### Basic Installation
```bash
# Clone repository
git clone https://github.com/yourusername/Aipetstore.git
cd Aipetstore

# Install dependencies
pip install -r requirements.txt

# Test installation
python test_installation.py
```

### Installation with Virtual Environment
```bash
# Create virtual environment
python -m venv venv

# Activate (Linux/Mac)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate

# Install
pip install -r requirements.txt
```

---

## Training Examples

### Example 1: Basic Training
```bash
python train.py --config config.yaml
```

### Example 2: Training with Custom Epochs
```bash
python train.py --config config.yaml --epochs 30
```

### Example 3: Training with Smaller Batch Size (for limited GPU memory)
```bash
python train.py --config config.yaml --batch-size 4
```

### Example 4: CPU-Only Training
```bash
python train.py --config config.yaml --no-cuda
```

### Example 5: Resume Training from Checkpoint
```bash
python train.py --config config.yaml --resume models/checkpoints/checkpoint_epoch_10.pth
```

### Example 6: Training with Optimization
```bash
python train.py --config config.yaml --optimize
```
This will automatically quantize and prune the model after training.

### Example 7: Quick Test Training (2 epochs)
First, modify `config.yaml`:
```yaml
training:
  num_epochs: 2
```

Then run:
```bash
python train.py --config config.yaml
```

---

## Inference Examples

### Example 1: Single Image Inference
```bash
python inference.py \
  --model models/checkpoints/best_model.pth \
  --image path/to/pet_image.jpg
```

**Output:**
```
Results for: pet_image.jpg
1. Golden Retriever            Confidence: 94.23%
2. Labrador Retriever          Confidence: 3.45%
3. Irish Setter                Confidence: 1.12%
```

### Example 2: Show Top-5 Predictions
```bash
python inference.py \
  --model models/checkpoints/best_model.pth \
  --image pet.jpg \
  --top-k 5
```

### Example 3: Process Directory of Images
```bash
python inference.py \
  --model models/checkpoints/best_model.pth \
  --directory path/to/pet_images/
```

This will:
- Process all images in the directory
- Save results to JSON file
- Display summary of predictions

### Example 4: CPU-Only Inference
```bash
python inference.py \
  --model models/checkpoints/best_model.pth \
  --image pet.jpg \
  --no-cuda
```

---

## Real-time Camera Examples

### Example 1: Basic Camera Inference
```bash
python inference.py \
  --model models/checkpoints/best_model.pth \
  --camera
```
Press 'q' to quit.

### Example 2: Use Different Camera
```bash
python inference.py \
  --model models/checkpoints/best_model.pth \
  --camera \
  --camera-id 1
```

### Example 3: Record Video Output
```bash
python inference.py \
  --model models/checkpoints/best_model.pth \
  --camera \
  --save-video
```
Output will be saved as `output.mp4`.

### Example 4: Headless Camera (No Display)
```bash
python inference.py \
  --model models/checkpoints/best_model.pth \
  --camera \
  --no-display
```
Useful for Raspberry Pi without display.

---

## Custom Dataset Examples

### Example 1: Prepare Custom Dataset

**Directory structure:**
```
data/my_pets/
├── golden_retriever/
│   ├── img1.jpg
│   ├── img2.jpg
├── persian_cat/
│   ├── img1.jpg
│   ├── img2.jpg
```

**Update breed list in `src/utils.py`:**
```python
def get_pet_breeds():
    return [
        "golden_retriever",
        "persian_cat",
        # ... more breeds
    ]
```

**Update `config.yaml`:**
```yaml
dataset:
  data_dir: "./data/my_pets"
  num_classes: 2  # Number of breeds
```

**Train:**
```bash
python train.py --config config.yaml
```

### Example 2: Using Custom Image Size

**Edit `config.yaml`:**
```yaml
model:
  image_size: 224  # or 448 for better accuracy
```

---

## Deployment Examples

### Example 1: Export to ONNX
```python
from src.training import ModelOptimizer
from src.model_adapter import QwenModelAdapter
from src.utils import load_config
import torch

# Load config and model
config = load_config('config.yaml')
model = QwenModelAdapter(config)

# Load trained weights
checkpoint = torch.load('models/checkpoints/best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])

# Export to ONNX
optimizer = ModelOptimizer(config)
dummy_input = torch.randn(1, 3, 448, 448)
optimizer.export_to_onnx(
    model,
    dummy_input,
    'models/deployed/pet_classifier.onnx'
)
```

### Example 2: Quantize Model for Raspberry Pi
```python
from src.training import ModelOptimizer
from src.utils import load_config

config = load_config('config.yaml')
optimizer = ModelOptimizer(config)

# Load model
model = load_trained_model()

# Quantize
quantized_model = optimizer.quantize_model(model)

# Save
torch.save(quantized_model.state_dict(), 'models/deployed/quantized_model.pth')
```

### Example 3: Convert to MNN Format
```bash
# First export to ONNX
python train.py --optimize

# Then convert using MNN tools
MNNConvert -f ONNX \
  --modelFile models/deployed/pet_classifier.onnx \
  --MNNModel models/deployed/pet_classifier.mnn \
  --bizCode AIPetStore
```

---

## Advanced Examples

### Example 1: Custom Training Loop
```python
from src.utils import load_config, setup_logging
from src.data_preprocessing import prepare_oxford_pet_data, DataPreprocessor
from src.model_adapter import QwenModelAdapter
from src.training import Trainer
import torch

# Setup
config = load_config('config.yaml')
logger = setup_logging()

# Prepare data
train_dataset, test_dataset = prepare_oxford_pet_data(config)
preprocessor = DataPreprocessor(config)
train_loader, val_loader = preprocessor.create_dataloaders(train_dataset, test_dataset)

# Create model
model = QwenModelAdapter(config)

# Freeze base model for faster training
model.freeze_base_model()

# Create trainer
trainer = Trainer(
    model=model,
    config=config,
    train_loader=train_loader,
    val_loader=val_loader,
    breed_names=get_pet_breeds()
)

# Train
history = trainer.train()

# Save
torch.save(model.state_dict(), 'my_custom_model.pth')
```

### Example 2: Batch Prediction with Custom Processing
```python
from src.inference import InferenceEngine
from src.model_adapter import QwenModelAdapter
from src.utils import load_config
import glob
from PIL import Image

# Setup
config = load_config('config.yaml')
model = QwenModelAdapter(config)
engine = InferenceEngine(model, config, 'models/checkpoints/best_model.pth')

# Get all images
image_paths = glob.glob('path/to/images/*.jpg')

# Batch predict
results = []
for img_path in image_paths:
    prediction = engine.predict(img_path, return_top_k=1)
    results.append({
        'path': img_path,
        'breed': prediction[0]['breed_name'],
        'confidence': prediction[0]['confidence']
    })

# Filter high-confidence predictions
high_confidence = [r for r in results if r['confidence'] > 0.9]
print(f"High confidence predictions: {len(high_confidence)}/{len(results)}")
```

### Example 3: Real-time Inference with Custom Processing
```python
from src.inference import RealTimeInference, InferenceEngine
from src.model_adapter import QwenModelAdapter
from src.utils import load_config
import cv2

# Setup
config = load_config('config.yaml')
model = QwenModelAdapter(config)
engine = InferenceEngine(model, config, 'models/checkpoints/best_model.pth')

# Create real-time inference
realtime = RealTimeInference(engine, camera_id=0)

# Start camera
realtime.start_camera()

# Custom loop
breed_history = []
try:
    while True:
        # Capture and predict
        result = realtime.capture_and_predict()
        
        if result:
            breed_history.append(result['breed_name'])
            
            # Keep last 30 predictions
            if len(breed_history) > 30:
                breed_history.pop(0)
            
            # Find most common breed (stabilization)
            from collections import Counter
            most_common = Counter(breed_history).most_common(1)
            stable_breed = most_common[0][0]
            
            print(f"Detected: {stable_breed}")
            
except KeyboardInterrupt:
    print("Stopped")
finally:
    realtime.stop_camera()
```

### Example 4: Fine-tuning on Custom Data
```python
from src.model_adapter import QwenModelAdapter
from src.training import Trainer
from src.data_preprocessing import PetDataset, DataPreprocessor
from src.utils import load_config, get_pet_breeds
from torch.utils.data import DataLoader

# Load pre-trained model
config = load_config('config.yaml')
model = QwenModelAdapter(config)

# Load checkpoint
checkpoint = torch.load('models/checkpoints/best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])

# Prepare custom dataset
# (Assuming you have image_paths and labels)
custom_dataset = PetDataset(
    image_paths=your_image_paths,
    labels=your_labels,
    breed_names=get_pet_breeds(),
    config=config,
    is_train=True
)

# Create dataloader
custom_loader = DataLoader(custom_dataset, batch_size=8, shuffle=True)

# Fine-tune with lower learning rate
config['training']['learning_rate'] = 1e-6  # Lower LR for fine-tuning
config['training']['num_epochs'] = 5  # Fewer epochs

# Unfreeze base model for fine-tuning
model.unfreeze_base_model()

# Train
trainer = Trainer(model, config, custom_loader, val_loader, get_pet_breeds())
trainer.train()
```

---

## Performance Tips

### Tip 1: Speed Up Training
```yaml
# config.yaml
training:
  batch_size: 16  # Increase if you have GPU memory
  mixed_precision: true  # Enable FP16
  gradient_accumulation_steps: 4  # Simulate larger batch
```

### Tip 2: Improve Accuracy
```yaml
# config.yaml
dataset:
  image_size: 448  # Larger images
  augmentation:
    enabled: true  # More augmentation

training:
  num_epochs: 30  # More epochs
  learning_rate: 5.0e-6  # Fine-tune LR
```

### Tip 3: Optimize for Edge Devices
```bash
# After training
python train.py --optimize

# This will:
# - Quantize to INT8
# - Prune 30% of parameters
# - Export to ONNX/TorchScript
```

---

## Troubleshooting Examples

### Issue: Out of Memory
**Solution:**
```bash
python train.py --batch-size 2 --config config.yaml
```

### Issue: Poor Accuracy on Specific Breed
**Solution:** Add more training data for that breed and retrain.

### Issue: Slow Inference
**Solution:** Use quantized model:
```bash
python train.py --optimize
python inference.py --model models/deployed/quantized_model.pth --image test.jpg
```

---

For more examples, check the [GitHub repository](https://github.com/yourusername/Aipetstore) or open an issue!

