"""
Test script to verify Aipetstore installation.
Run this to ensure all dependencies are installed correctly.

Usage:
    python test_installation.py
"""

import sys
import importlib

def test_import(module_name, package_name=None):
    """Test if a module can be imported."""
    try:
        importlib.import_module(module_name)
        display_name = package_name or module_name
        print(f"[OK] {display_name}")
        return True
    except ImportError as e:
        display_name = package_name or module_name
        print(f"[FAIL] {display_name} - {str(e)}")
        return False

def main():
    """Run installation tests."""
    print("=" * 80)
    print("Aipetstore Installation Test")
    print("=" * 80)
    
    print("\nTesting core dependencies...")
    print("-" * 80)
    
    tests = [
        ("torch", "PyTorch"),
        ("torchvision", "TorchVision"),
        ("transformers", "Transformers"),
        ("cv2", "OpenCV (cv2)"),
        ("PIL", "Pillow"),
        ("numpy", "NumPy"),
        ("pandas", "Pandas"),
        ("sklearn", "Scikit-learn"),
        ("tqdm", "tqdm"),
        ("yaml", "PyYAML"),
        ("matplotlib", "Matplotlib"),
        ("seaborn", "Seaborn"),
    ]
    
    results = []
    for module, name in tests:
        results.append(test_import(module, name))
    
    print("\nTesting Aipetstore modules...")
    print("-" * 80)
    
    aipetstore_tests = [
        ("src.utils", "Utils"),
        ("src.data_preprocessing", "Data Preprocessing"),
        ("src.model_adapter", "Model Adapter"),
        ("src.training", "Training"),
        ("src.inference", "Inference"),
    ]
    
    for module, name in aipetstore_tests:
        results.append(test_import(module, name))
    
    # Check PyTorch CUDA availability
    print("\nChecking PyTorch CUDA support...")
    print("-" * 80)
    
    try:
        import torch
        if torch.cuda.is_available():
            print(f"[OK] CUDA available - Version: {torch.version.cuda}")
            print(f"  GPU(s): {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"    - {torch.cuda.get_device_name(i)}")
        else:
            print("[INFO] CUDA not available (CPU only)")
            print("  Note: Training will be slower without GPU")
    except Exception as e:
        print(f"[FAIL] Error checking CUDA: {e}")
    
    # Check file structure
    print("\nChecking file structure...")
    print("-" * 80)
    
    import os
    
    required_files = [
        "config.yaml",
        "requirements.txt",
        "train.py",
        "inference.py",
        "demo.py",
        "README.md",
        "src/__init__.py",
    ]
    
    required_dirs = [
        "src",
        "data",
        "models",
        "models/pretrained",
        "models/checkpoints",
        "models/deployed",
        "logs",
    ]
    
    file_results = []
    for file in required_files:
        exists = os.path.exists(file)
        file_results.append(exists)
        status = "[OK]" if exists else "[FAIL]"
        print(f"{status} {file}")
    
    for dir in required_dirs:
        exists = os.path.isdir(dir)
        file_results.append(exists)
        status = "[OK]" if exists else "[FAIL]"
        print(f"{status} {dir}/")
    
    # Summary
    print("\n" + "=" * 80)
    print("Summary")
    print("=" * 80)
    
    total_tests = len(results) + len(file_results)
    passed_tests = sum(results) + sum(file_results)
    
    print(f"Total tests: {total_tests}")
    print(f"Passed: {passed_tests}")
    print(f"Failed: {total_tests - passed_tests}")
    
    if all(results) and all(file_results):
        print("\n[SUCCESS] All tests passed! Installation is complete.")
        print("\nNext steps:")
        print("  1. Run demo: python demo.py")
        print("  2. Train model: python train.py --config config.yaml")
        print("  3. Run inference: python inference.py --model <model_path> --image <image_path>")
        return 0
    else:
        print("\n[WARNING] Some tests failed. Please install missing dependencies:")
        print("  pip install -r requirements.txt")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)

