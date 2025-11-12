# 🚀 Getting Started with Aipetstore

Welcome to Aipetstore! This guide will help you get started quickly.

## 📚 Documentation Navigation

Choose your path based on your needs:

### 🆕 New Users - Start Here!
1. **[QUICKSTART.md](QUICKSTART.md)** - Get running in 5 minutes
2. **[README.md](README.md)** - Full overview and features
3. **[demo.py](demo.py)** - Run quick demo

### 👨‍💻 Developers
1. **[ARCHITECTURE.md](ARCHITECTURE.md)** - System design and architecture
2. **[EXAMPLES.md](EXAMPLES.md)** - Code examples and usage patterns
3. **[Source Code](src/)** - Browse the implementation

### 📊 Project Managers
1. **[PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)** - Complete project status
2. **[README.md](README.md)** - Features and capabilities

---

## ⚡ Quick Commands

### 1. Installation (2 minutes)
```bash
# Clone and install
git clone https://github.com/yourusername/Aipetstore.git
cd Aipetstore
pip install -r requirements.txt

# Verify installation
python test_installation.py
```

### 2. Quick Demo (30 seconds)
```bash
python demo.py
```

### 3. Training (2-4 hours)
```bash
# Full training
python train.py --config config.yaml

# Quick test (2 epochs)
python train.py --config config.yaml --epochs 2
```

### 4. Inference
```bash
# Single image
python inference.py --model models/checkpoints/best_model.pth --image pet.jpg

# Real-time camera
python inference.py --model models/checkpoints/best_model.pth --camera
```

---

## 📋 What Can You Do?

### ✅ Image Classification
Classify pet breeds from images with high accuracy (>85%)

### ✅ Real-time Detection
Use your webcam for live pet breed detection

### ✅ Batch Processing
Process directories of images automatically

### ✅ Edge Deployment
Deploy optimized models to Raspberry Pi 4B

### ✅ Custom Training
Train on your own pet dataset

---

## 🎯 Choose Your Path

### Path 1: I Want to Try It Now (5 minutes)
```bash
# 1. Install
pip install -r requirements.txt

# 2. Run demo
python demo.py

# 3. Done! (You can't run inference yet without a trained model)
```

### Path 2: I Want to Train a Model (4 hours)
```bash
# 1. Install
pip install -r requirements.txt

# 2. Train
python train.py --config config.yaml

# 3. Test inference
python inference.py --model models/checkpoints/best_model.pth --image test.jpg
```

### Path 3: I Have a Pre-trained Model (1 minute)
```bash
# 1. Install
pip install -r requirements.txt

# 2. Place your model at: models/checkpoints/best_model.pth

# 3. Run inference
python inference.py --model models/checkpoints/best_model.pth --image test.jpg
```

### Path 4: I Want to Deploy to Raspberry Pi (30 minutes)
```bash
# 1. Train and optimize
python train.py --config config.yaml --optimize

# 2. Transfer files to Raspberry Pi:
#    - models/deployed/pet_classifier.onnx
#    - inference.py
#    - config.yaml
#    - src/

# 3. Run on Raspberry Pi
python inference.py --model models/deployed/pet_classifier.onnx --camera --no-cuda
```

---

## 📖 Documentation Map

```
Aipetstore Documentation
│
├─ 🚀 GETTING_STARTED.md (You are here)
│   └─ Quick navigation and commands
│
├─ ⚡ QUICKSTART.md
│   └─ 5-minute tutorial with examples
│
├─ 📘 README.md
│   └─ Complete overview, features, and usage
│
├─ 💡 EXAMPLES.md
│   └─ Comprehensive code examples
│
├─ 🏗️ ARCHITECTURE.md
│   └─ System design and technical details
│
└─ 📊 PROJECT_SUMMARY.md
    └─ Project completion status and metrics
```

---

## 🔧 System Requirements Quick Check

### Minimum (Training)
- Python 3.8+
- 8GB RAM
- 10GB storage
- CPU (will be slow)

### Recommended (Training)
- Python 3.9+
- 16GB RAM
- 20GB storage
- NVIDIA GPU with 8GB+ VRAM

### Minimum (Inference)
- Python 3.8+
- 4GB RAM
- 5GB storage
- Any CPU

---

## 🆘 Quick Troubleshooting

### "Module not found" error
```bash
pip install -r requirements.txt
```

### "CUDA out of memory"
```bash
# Reduce batch size in config.yaml
python train.py --batch-size 4
```

### "Camera not found"
```bash
# Try different camera ID
python inference.py --model ... --camera --camera-id 1
```

### "Training too slow"
```bash
# Use GPU or enable mixed precision (already default)
# Check config.yaml: training.mixed_precision = true
```

---

## 📚 Learn More

- **Full Documentation**: [README.md](README.md)
- **Architecture Details**: [ARCHITECTURE.md](ARCHITECTURE.md)
- **Code Examples**: [EXAMPLES.md](EXAMPLES.md)
- **Quick Start**: [QUICKSTART.md](QUICKSTART.md)

---

## 🎉 Ready to Start!

Choose your path above and get started. If you're unsure, we recommend:

1. Run `python demo.py` first
2. Read [QUICKSTART.md](QUICKSTART.md)
3. Try training with `python train.py --epochs 2` (quick test)
4. Explore [EXAMPLES.md](EXAMPLES.md) for more

---

**Happy Pet Classifying! 🐾**

