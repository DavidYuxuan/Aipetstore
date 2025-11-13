@echo off
REM Conda Installation Script for Aipetstore (Windows)
REM Run this in Anaconda Prompt

echo Creating conda environment: aipetstore

REM Step 1: Create new conda environment with Python 3.10
call conda create -n aipetstore python=3.10 -y

REM Step 2: Activate the environment
call conda activate aipetstore

REM Step 3: Install PyTorch and related packages via conda
call conda install pytorch torchvision -c pytorch -y

REM Step 4: Install data processing packages via conda
call conda install numpy pandas matplotlib seaborn scikit-learn -c conda-forge -y

REM Step 5: Install opencv via conda-forge
call conda install opencv -c conda-forge -y

REM Step 6: Install remaining packages via pip
pip install transformers accelerate
pip install tqdm pyyaml
pip install onnx onnxruntime
pip install modelscope
pip install Pillow

REM Step 7: Verify installation
python -c "import torch; print('PyTorch:', torch.__version__)"
python -c "import cv2; print('OpenCV:', cv2.__version__)"

echo Installation complete! Environment: aipetstore
echo.
echo To activate: conda activate aipetstore
pause

