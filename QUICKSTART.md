# 🚀 Quick Start Guide

This guide will help you get started with Aipetstore in 5 minutes!

## Step 1: Installation (2 minutes)

```bash
# Clone the repository
git clone https://github.com/yourusername/Aipetstore.git
cd Aipetstore

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Step 2: Quick Demo (1 minute)

Test the framework without training:

```bash
python demo.py
```

This will:
- Load configuration
- Create model architecture
- Display supported breeds
- Show framework statistics

## Step 3: Train Model (Varies)

### Option A: Full Training (2-4 hours with GPU)

```bash
python train.py --config config.yaml
```

### Option B: Quick Test Training (10 minutes)

Edit `config.yaml` first:
```yaml
training:
  num_epochs: 2  # Change from 20 to 2
  batch_size: 8
```

Then run:
```bash
python train.py --config config.yaml
```

### Option C: Use Pre-trained Weights (Recommended for testing)

If you have pre-trained weights:
```bash
# Place your model in models/checkpoints/best_model.pth
# Then skip to Step 4
```

## Step 4: Run Inference (30 seconds)

### Test with a single image:

```bash
# Download a test image (or use your own)
wget https://example.com/sample_pet.jpg -O test_pet.jpg

# Run inference
python inference.py \
  --model models/checkpoints/best_model.pth \
  --image test_pet.jpg \
  --top-k 3
```

### Test with camera (real-time):

```bash
python inference.py \
  --model models/checkpoints/best_model.pth \
  --camera
```

Press 'q' to quit the camera view.

## Expected Output

### Training Output:
```
================================================================================
Aipetstore - Pet Breed Classification Training
================================================================================
Using device: cuda
Training samples: 5912
Validation samples: 1478
Batch size: 8

Epoch 1/20 - Train Loss: 2.3456, Train Acc: 0.4521, Val Loss: 1.9876, Val Acc: 0.5234
Epoch 2/20 - Train Loss: 1.8765, Train Acc: 0.6123, Val Loss: 1.6543, Val Acc: 0.6512
...
Best validation accuracy: 0.8823
```

### Inference Output:
```
================================================================================
Results for: test_pet.jpg
================================================================================
1. Golden Retriever                Confidence: 92.34%
2. Labrador Retriever              Confidence: 5.67%
3. Irish Setter                    Confidence: 1.23%

Inference time: 0.0234s
================================================================================
```

## Common Issues & Solutions

### Issue 1: CUDA Out of Memory
**Solution**: Reduce batch size in config.yaml
```yaml
training:
  batch_size: 4  # Reduce from 8 to 4
```

### Issue 2: Dataset Download Fails
**Solution**: Manually download from:
https://www.robots.ox.ac.uk/~vgg/data/pets/

### Issue 3: Camera Not Found
**Solution**: Try different camera ID:
```bash
python inference.py --model ... --camera --camera-id 1
```

### Issue 4: Slow Training
**Solution**: Enable mixed precision (already enabled by default):
```yaml
training:
  mixed_precision: true
```

## Next Steps

1. **Optimize for Raspberry Pi**:
   ```bash
   python train.py --optimize
   ```

2. **Process a directory of images**:
   ```bash
   python inference.py --model models/checkpoints/best_model.pth --directory path/to/images/
   ```

3. **Customize for your breeds**:
   - Edit `src/utils.py` → `get_pet_breeds()`
   - Update `config.yaml` → `num_classes`
   - Organize your dataset in `data/`

4. **Fine-tune parameters**:
   - Adjust learning rate, epochs, augmentation in `config.yaml`
   - Experiment with different image sizes (224 vs 448)

## Hardware Recommendations

### Training:
- **Minimum**: CPU, 8GB RAM, 10GB storage
- **Recommended**: NVIDIA GPU with 8GB+ VRAM, 16GB RAM
- **Optimal**: NVIDIA RTX 3090/4090, 32GB RAM

### Inference:
- **Desktop**: Any modern CPU, 4GB RAM
- **Edge Device**: Raspberry Pi 4B (4GB+), Jetson Nano
- **Mobile**: (Future support planned)

## Getting Help

- **Documentation**: See full [README.md](README.md)
- **Issues**: Open an issue on GitHub
- **Examples**: Check `examples/` directory (coming soon)

---

**You're all set! Happy pet classifying! 🐾**

