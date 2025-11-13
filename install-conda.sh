#!/bin/bash
# Conda Installation Script for Aipetstore
# For Windows: Use Anaconda Prompt or conda-enabled PowerShell

# Step 1: Create new conda environment with Python 3.10
conda create -n aipetstore python=3.10 -y

# Step 2: Activate the environment
conda activate aipetstore

# Step 3: Install PyTorch and related packages via conda
conda install pytorch torchvision -c pytorch -y

# Step 4: Install data processing packages via conda
conda install numpy pandas matplotlib seaborn scikit-learn -c conda-forge -y

# Step 5: Install opencv via conda-forge
conda install opencv -c conda-forge -y

# Step 6: Install remaining packages via pip
pip install transformers accelerate
pip install tqdm pyyaml
pip install onnx onnxruntime
pip install modelscope
pip install Pillow

# Step 7: Verify installation
python -c "import torch; print('PyTorch:', torch.__version__)"
python -c "import cv2; print('OpenCV:', cv2.__version__)"

echo "Installation complete! Environment: aipetstore"

