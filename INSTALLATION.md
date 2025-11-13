# 🔧 Installation Guide

This guide provides multiple installation methods to help you get Aipetstore running.

## 📋 Prerequisites

- **Python**: 3.8, 3.9, 3.10, or 3.11 (3.14 may have compatibility issues)
- **pip**: Latest version recommended
- **Git**: For cloning the repository

---

## 🚀 Installation Methods

### Method 1: Standard Installation (Recommended)

This is the recommended method for most users:

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/Aipetstore.git
cd Aipetstore

# 2. Create virtual environment (recommended)
python -m venv venv

# 3. Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate

# 4. Upgrade pip
python -m pip install --upgrade pip

# 5. Install dependencies
pip install -r requirements.txt
```

---

### Method 2: Minimal Installation (If Method 1 Fails)

Install only essential packages first:

```bash
# 1. Install minimal requirements
pip install -r requirements-minimal.txt

# 2. Test if it works
python demo.py

# 3. Install additional packages as needed
pip install modelscope matplotlib seaborn
```

---

### Method 3: Step-by-Step Installation

Install packages one by one to identify problematic packages:

```bash
# Core ML packages
pip install torch torchvision
pip install transformers

# Data processing
pip install opencv-python Pillow numpy pandas

# Utilities
pip install tqdm scikit-learn pyyaml

# Export/deployment
pip install onnx onnxruntime

# Optional: Qwen model support
pip install modelscope

# Optional: Visualization
pip install matplotlib seaborn
```

---

### Method 4: Windows-Specific Installation

For Windows users, some packages may need special handling:

```bash
# 1. Install PyTorch with CUDA support (if you have NVIDIA GPU)
# Visit: https://pytorch.org/get-started/locally/
# Example for CUDA 11.8:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 2. Install other packages
pip install transformers opencv-python Pillow numpy pandas
pip install tqdm scikit-learn pyyaml onnx onnxruntime

# 3. Optional packages
pip install modelscope matplotlib seaborn
```

---

### Method 5: CPU-Only Installation

If you don't have a GPU or want CPU-only:

```bash
# Install CPU version of PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install other packages
pip install -r requirements-minimal.txt
```

---

## 🔍 Troubleshooting Common Issues

### Issue 1: "No module named 'torch'"

**Solution:**
```bash
pip install torch torchvision
```

For GPU support:
```bash
# CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### Issue 2: "ERROR: Could not find a version that satisfies the requirement qwen-vl-utils"

**Solution:** This package is optional and not available on PyPI. Skip it:
```bash
# It's been removed from requirements.txt
# The framework will work without it
```

### Issue 3: "ERROR: Could not find a version that satisfies the requirement MNN"

**Solution:** MNN is optional for advanced deployment:
```bash
# Skip MNN for now (only needed for Raspberry Pi deployment)
# Install it separately later if needed:
pip install MNN
```

### Issue 4: "Microsoft Visual C++ 14.0 or greater is required" (Windows)

**Solution:** Install Visual C++ Build Tools:
1. Download from: https://visualstudio.microsoft.com/visual-cpp-build-tools/
2. Install "Desktop development with C++"
3. Retry pip install

### Issue 5: "ERROR: Failed building wheel for opencv-python"

**Solution:**
```bash
# Install pre-built binary
pip install opencv-python-headless
# OR
pip install --upgrade pip
pip install opencv-python
```

### Issue 6: Python version compatibility

**Check your Python version:**
```bash
python --version
```

**Recommended versions:**
- Python 3.8, 3.9, 3.10, or 3.11
- Python 3.12+ may have compatibility issues with some packages

**If you have Python 3.12+:**
```bash
# Install compatible versions
pip install torch torchvision
pip install "transformers<4.37.0"
pip install opencv-python Pillow "numpy<2.0.0" pandas
pip install tqdm scikit-learn pyyaml
```

### Issue 7: "pip is not recognized"

**Solution:**
```bash
# Use python -m pip instead
python -m pip install -r requirements.txt
```

### Issue 8: SSL Certificate Error

**Solution:**
```bash
pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org -r requirements.txt
```

### Issue 9: Permission Denied (Linux/Mac)

**Solution:**
```bash
# Use --user flag
pip install --user -r requirements.txt

# OR use sudo (not recommended)
sudo pip install -r requirements.txt

# OR use virtual environment (recommended)
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Issue 10: Out of Memory during Installation

**Solution:**
```bash
# Install packages one at a time
pip install torch
pip install torchvision
pip install transformers
# ... continue with other packages
```

---

## ✅ Verify Installation

After installation, verify everything works:

```bash
# Test 1: Check Python packages
python test_installation.py

# Test 2: Run demo
python demo.py

# Test 3: Import in Python
python -c "import torch; print('PyTorch:', torch.__version__)"
python -c "import cv2; print('OpenCV:', cv2.__version__)"
python -c "import transformers; print('Transformers:', transformers.__version__)"
```

---

## 📦 Package Versions

### Tested Configurations

**Configuration 1: Latest (Recommended)**
```
Python 3.10
torch==2.1.0
torchvision==0.16.0
transformers==4.35.0
opencv-python==4.8.1
```

**Configuration 2: Stable**
```
Python 3.9
torch==2.0.1
torchvision==0.15.2
transformers==4.30.0
opencv-python==4.8.0
```

**Configuration 3: Minimal**
```
Python 3.8
torch==2.0.0
torchvision==0.15.0
opencv-python==4.7.0
```

---

## 🐳 Alternative: Docker Installation (Advanced)

If you're familiar with Docker:

```dockerfile
# Create a file named Dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy and install requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

CMD ["python", "demo.py"]
```

```bash
# Build and run
docker build -t aipetstore .
docker run -it aipetstore
```

---

## 🍎 macOS-Specific Installation

For macOS users (especially with M1/M2 chips):

```bash
# 1. Install Xcode Command Line Tools
xcode-select --install

# 2. Install Homebrew (if not installed)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# 3. Install Python 3.10
brew install python@3.10

# 4. Create virtual environment
python3.10 -m venv venv
source venv/bin/activate

# 5. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🐧 Linux-Specific Installation

For Ubuntu/Debian:

```bash
# 1. Install system dependencies
sudo apt-get update
sudo apt-get install -y python3-pip python3-venv
sudo apt-get install -y libgl1-mesa-glx libglib2.0-0

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install packages
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 📞 Getting Help

If you're still having issues:

1. **Check Python version**: `python --version` (should be 3.8-3.11)
2. **Check pip version**: `pip --version`
3. **Try minimal installation**: `pip install -r requirements-minimal.txt`
4. **Check error messages** and search for specific errors
5. **Open an issue** on GitHub with:
   - Your Python version
   - Your OS (Windows/Mac/Linux)
   - Full error message
   - Output of `pip list`

---

## 🎯 Quick Start After Installation

Once installation is complete:

```bash
# Verify installation
python test_installation.py

# Run demo
python demo.py

# Start training (optional)
python train.py --config config.yaml --epochs 2

# Run inference (after training)
python inference.py --model models/checkpoints/best_model.pth --image test.jpg
```

---

## 📚 Additional Resources

- **PyTorch Installation**: https://pytorch.org/get-started/locally/
- **Python Virtual Environments**: https://docs.python.org/3/tutorial/venv.html
- **pip Documentation**: https://pip.pypa.io/en/stable/

---

**Still having issues? Try the minimal installation first, then add packages gradually!**

