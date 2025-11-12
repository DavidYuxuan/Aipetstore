# 🏗️ Aipetstore Architecture

## System Overview

Aipetstore is built on a modular architecture with 4 core modules that work together to provide end-to-end pet breed classification.

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          AIPETSTORE FRAMEWORK                            │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌────────────────┐      ┌────────────────┐      ┌────────────────┐   │
│  │   Module 1:    │      │   Module 2:    │      │   Module 3:    │   │
│  │      Data      │─────▶│     Qwen       │─────▶│   Training &   │   │
│  │ Preprocessing  │      │Model Adaptation│      │  Optimization  │   │
│  └────────────────┘      └────────────────┘      └────────────────┘   │
│         │                        │                        │            │
│         │                        │                        │            │
│         └────────────────────────┴────────────────────────┘            │
│                                  │                                     │
│                                  ▼                                     │
│                        ┌────────────────┐                              │
│                        │   Module 4:    │                              │
│                        │   Inference &  │                              │
│                        │   Deployment   │                              │
│                        └────────────────┘                              │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Module 1: Data Preprocessing

### Components
- **DataPreprocessor**: Main class for data handling
- **PetDataset**: PyTorch Dataset implementation
- **Data Augmentation Pipeline**: Transforms for training

### Data Flow
```
Raw Images → Load → Resize → Augment → Normalize → Batch → DataLoader
```

### Key Features
1. **Dataset Support**
   - Oxford IIIT Pet Dataset (built-in)
   - Custom dataset support
   - Automatic train/test split

2. **Preprocessing Pipeline**
   - Image resizing (224×224 or 448×448)
   - RGB normalization
   - Data augmentation (flip, crop, brightness, blur)

3. **Augmentation Techniques**
   ```python
   - Random horizontal flip (p=0.5)
   - Random resized crop (scale=0.8-1.0)
   - Color jitter (brightness, contrast, saturation)
   - Gaussian blur (optional)
   ```

### File: `src/data_preprocessing.py`
**Classes:**
- `DataPreprocessor`: Handles dataset loading and organization
- `PetDataset`: Custom dataset for multimodal input
- `prepare_oxford_pet_data()`: Helper function

---

## Module 2: Qwen Model Adaptation

### Architecture

```
Input Image (448×448×3)
        │
        ▼
┌───────────────────┐
│   Qwen3-VL Base   │  ← Pre-trained multimodal model
│      Model        │  ← Handles image + text input
└───────────────────┘
        │
        ▼ (Feature Extraction)
┌───────────────────┐
│  Feature Vector   │  ← High-level features (2048-D)
│    (Pooled)       │
└───────────────────┘
        │
        ▼
┌───────────────────┐
│ Classification    │  ← Custom head for 37 breeds
│      Head         │
│                   │
│  FC(2048→1024)    │
│  ReLU + Dropout   │
│  FC(1024→512)     │
│  ReLU + Dropout   │
│  FC(512→37)       │
└───────────────────┘
        │
        ▼
   Output Logits (37)
        │
        ▼ (Softmax)
  Breed Probabilities
```

### Key Components

1. **Base Model (Qwen3-VL)**
   - Pre-trained on large-scale image-text data
   - Multimodal understanding
   - Feature extraction backbone

2. **Classification Head**
   ```python
   Sequential(
       Linear(feature_dim → 1024),
       ReLU(),
       Dropout(0.3),
       Linear(1024 → 512),
       ReLU(),
       Dropout(0.2),
       Linear(512 → 37)
   )
   ```

3. **Input Processing**
   - Image: Preprocessed tensor
   - Text Prompt: "Please identify the breed of pet in the following image:"
   - Combined multimodal input

### File: `src/model_adapter.py`
**Classes:**
- `QwenModelAdapter`: Main model wrapper
- `QwenVLProcessor`: Input/output formatting

---

## Module 3: Training & Optimization

### Training Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│                      TRAINING LOOP                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  For each epoch:                                                │
│    ┌─────────────────────────────────────────────────┐         │
│    │  1. Forward Pass                                 │         │
│    │     - Get batch from DataLoader                 │         │
│    │     - Model prediction                          │         │
│    │     - Calculate loss (CrossEntropy)             │         │
│    └─────────────────────────────────────────────────┘         │
│                        │                                        │
│                        ▼                                        │
│    ┌─────────────────────────────────────────────────┐         │
│    │  2. Backward Pass                                │         │
│    │     - Gradient computation                       │         │
│    │     - Optimizer step (AdamW)                    │         │
│    │     - Update learning rate (scheduler)          │         │
│    └─────────────────────────────────────────────────┘         │
│                        │                                        │
│                        ▼                                        │
│    ┌─────────────────────────────────────────────────┐         │
│    │  3. Validation                                   │         │
│    │     - Evaluate on validation set                │         │
│    │     - Calculate metrics                         │         │
│    │     - Early stopping check                      │         │
│    └─────────────────────────────────────────────────┘         │
│                        │                                        │
│                        ▼                                        │
│    ┌─────────────────────────────────────────────────┐         │
│    │  4. Checkpoint                                   │         │
│    │     - Save if best accuracy                     │         │
│    │     - Log metrics                               │         │
│    └─────────────────────────────────────────────────┘         │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### Optimization Techniques

1. **Training Optimizations**
   - Mixed Precision (FP16) - 2× faster training
   - Gradient Accumulation - Simulate larger batches
   - Early Stopping - Prevent overfitting
   - Learning Rate Scheduling - Cosine annealing

2. **Model Optimizations**
   ```
   Original Model
        │
        ▼
   ┌─────────────┐
   │   Pruning   │  Remove 30% of parameters
   └─────────────┘
        │
        ▼
   ┌─────────────┐
   │ Quantization│  Convert FP32 → INT8
   └─────────────┘
        │
        ▼
   Optimized Model (3-4× smaller, 2-3× faster)
   ```

3. **Export Formats**
   - PyTorch (.pth)
   - ONNX (.onnx) - Cross-platform
   - TorchScript (.pt) - Production deployment
   - MNN (.mnn) - Mobile/embedded devices

### File: `src/training.py`
**Classes:**
- `Trainer`: Main training orchestrator
- `EarlyStopping`: Training control
- `ModelOptimizer`: Quantization & pruning

---

## Module 4: Inference & Deployment

### Inference Pipeline

```
Input
  │
  ├─ Single Image ──────┐
  ├─ Directory ─────────┤
  └─ Camera Feed ───────┤
                        │
                        ▼
                 ┌──────────────┐
                 │ Preprocessing │
                 └──────────────┘
                        │
                        ▼
                 ┌──────────────┐
                 │ Model Forward │
                 └──────────────┘
                        │
                        ▼
                 ┌──────────────┐
                 │   Softmax    │
                 └──────────────┘
                        │
                        ▼
                 ┌──────────────┐
                 │  Top-K Preds │
                 └──────────────┘
                        │
                        ▼
                 Output Results
```

### Inference Modes

1. **Single Image**
   ```python
   result = engine.predict(image_path)
   # {'breed_name': 'Golden Retriever', 'confidence': 0.94}
   ```

2. **Batch Processing**
   ```python
   results = engine.predict_from_directory(directory)
   # Process all images, save JSON results
   ```

3. **Real-time Camera**
   ```python
   realtime = RealTimeInference(engine)
   realtime.run()  # Live video feed with predictions
   ```

### Deployment Options

| Platform | Format | Optimization | Inference Time |
|----------|--------|--------------|----------------|
| Server (GPU) | PyTorch | FP32 | ~20ms |
| Server (CPU) | ONNX | INT8 | ~80ms |
| Raspberry Pi | MNN | INT8 | ~950ms |
| Mobile | TFLite | INT8 | TBD |

### File: `src/inference.py`
**Classes:**
- `InferenceEngine`: Single/batch inference
- `RealTimeInference`: Camera feed processing
- `ModelDeployer`: Export utilities

---

## Data Flow Architecture

### Training Flow
```
┌──────────────┐
│ Oxford IIIT  │
│ Pet Dataset  │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│   Dataset    │
│Organization  │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│   Data       │
│Augmentation  │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  DataLoader  │
└──────┬───────┘
       │
       ▼
┌──────────────┐     ┌──────────────┐
│  Qwen Model  │────▶│ Classification│
│   (Frozen)   │     │     Head     │
└──────────────┘     └──────┬────────┘
                             │
                             ▼
                      ┌──────────────┐
                      │   Training   │
                      │     Loop     │
                      └──────┬────────┘
                             │
                             ▼
                      ┌──────────────┐
                      │   Best Model │
                      │  Checkpoint  │
                      └──────┬────────┘
                             │
                             ▼
                      ┌──────────────┐
                      │ Optimization │
                      │& Quantization│
                      └──────┬────────┘
                             │
                             ▼
                      ┌──────────────┐
                      │   Deployed   │
                      │    Model     │
                      └──────────────┘
```

### Inference Flow
```
┌──────────────┐
│  Input Image │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ Preprocessing│
│  - Resize    │
│  - Normalize │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ Load Model   │
│  Checkpoint  │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│   Forward    │
│     Pass     │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  Get Top-K   │
│ Predictions  │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│Format Output │
│  - Breed     │
│  - Confidence│
│  - Time      │
└──────────────┘
```

---

## Configuration System

### config.yaml Structure
```yaml
dataset:
  # Dataset configuration
  
model:
  # Model selection and device
  
training:
  # Training hyperparameters
  
optimization:
  # Quantization and pruning settings
  
inference:
  # Inference parameters
  
deployment:
  # Export formats and targets
  
logging:
  # Logging configuration
```

All modules read from this central configuration file for consistency.

---

## File Structure

```
Aipetstore/
├── src/                          # Core modules
│   ├── __init__.py              # Package init
│   ├── data_preprocessing.py    # Module 1
│   ├── model_adapter.py         # Module 2
│   ├── training.py              # Module 3
│   ├── inference.py             # Module 4
│   └── utils.py                 # Shared utilities
│
├── train.py                     # Training entry point
├── inference.py                 # Inference entry point
├── demo.py                      # Quick demo
├── test_installation.py         # Installation test
│
├── config.yaml                  # Configuration
├── requirements.txt             # Dependencies
├── setup.py                     # Package setup
│
├── README.md                    # Main documentation
├── QUICKSTART.md               # Quick start guide
├── EXAMPLES.md                 # Usage examples
├── ARCHITECTURE.md             # This file
├── LICENSE                     # MIT License
├── .gitignore                  # Git ignore rules
│
├── data/                       # Dataset directory
├── models/                     # Model storage
│   ├── pretrained/            # Pre-trained weights
│   ├── checkpoints/           # Training checkpoints
│   └── deployed/              # Deployed models
└── logs/                       # Training logs
```

---

## Key Design Decisions

### 1. Modular Architecture
- Each module is independent and reusable
- Clear separation of concerns
- Easy to test and maintain

### 2. Configuration-Driven
- Single YAML file for all settings
- Easy to experiment with different configurations
- No code changes needed for common adjustments

### 3. Multi-Format Support
- PyTorch for training
- ONNX for portability
- TorchScript for production
- MNN for edge devices

### 4. Flexible Input Handling
- Single images for testing
- Batch processing for efficiency
- Real-time camera for deployment

### 5. Edge-Optimized
- Quantization reduces model size by 75%
- Pruning removes redundant parameters
- Optimized for Raspberry Pi 4B target

---

## Performance Characteristics

### Memory Requirements
- **Training**: 8GB GPU VRAM (minimum)
- **Inference (full)**: 2GB RAM
- **Inference (quantized)**: 512MB RAM

### Speed Benchmarks
- **Training**: ~4 hours (20 epochs, GPU)
- **Inference (GPU)**: 20ms/image
- **Inference (CPU)**: 80ms/image
- **Inference (RPi)**: 950ms/image

### Model Size
- **Original**: ~2.5GB
- **Quantized**: ~650MB
- **Pruned + Quantized**: ~450MB

---

## Extension Points

### Add New Breed
1. Update `get_pet_breeds()` in `src/utils.py`
2. Update `num_classes` in `config.yaml`
3. Prepare dataset
4. Retrain model

### Change Base Model
1. Update `model.name` in `config.yaml`
2. Modify `_load_base_model()` in `src/model_adapter.py`
3. Adjust feature dimension if needed

### Add New Augmentation
1. Modify `_get_train_transforms()` in `src/data_preprocessing.py`
2. Add configuration in `config.yaml`

### Custom Loss Function
1. Implement in `src/training.py`
2. Update `_setup_criterion()` method

---

## Future Enhancements

1. **Model Improvements**
   - Ensemble models
   - Attention mechanisms
   - Transfer learning from multiple sources

2. **Deployment**
   - TensorFlow Lite support
   - Web API (Flask/FastAPI)
   - Mobile app integration

3. **Features**
   - Multi-pet detection
   - Breed similarity visualization
   - Confidence calibration

4. **Performance**
   - Model distillation
   - Neural architecture search
   - Hardware acceleration (TensorRT)

---

For implementation details, see the source code in `src/` directory.

