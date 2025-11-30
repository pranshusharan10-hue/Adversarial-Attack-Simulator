"""
Setup Verification Script

Run this script to verify all dependencies are installed correctly.
"""

import sys

def check_imports():
    """Check if all required packages can be imported"""
    print("Checking imports...")
    print("-" * 50)
    
    required_packages = {
        'torch': 'PyTorch',
        'torchvision': 'Torchvision',
        'numpy': 'NumPy',
        'matplotlib': 'Matplotlib',
        'seaborn': 'Seaborn',
        'captum': 'Captum',
        'pytorch_grad_cam': 'Grad-CAM',
        'PIL': 'Pillow',
        'tqdm': 'tqdm',
        'sklearn': 'scikit-learn',
        'skimage': 'scikit-image',
        'scipy': 'SciPy',
    }
    
    optional_packages = {
        'streamlit': 'Streamlit (optional - for UI)',
    }
    
    failed = []
    success = []
    
    for module_name, display_name in required_packages.items():
        try:
            __import__(module_name)
            print(f"✓ {display_name}")
            success.append(display_name)
        except ImportError:
            print(f"✗ {display_name} - MISSING")
            failed.append(display_name)
    
    print("\nOptional packages:")
    for module_name, display_name in optional_packages.items():
        try:
            __import__(module_name)
            print(f"✓ {display_name}")
        except ImportError:
            print(f"○ {display_name} - Not installed (optional)")
    
    print("\n" + "-" * 50)
    
    if failed:
        print(f"\n❌ FAILED: {len(failed)} required package(s) missing:")
        for pkg in failed:
            print(f"   - {pkg}")
        print("\nPlease install missing packages:")
        print("   pip install -r requirements.txt")
        return False
    else:
        print(f"\n✅ SUCCESS: All {len(success)} required packages are installed!")
        return True

def check_cuda():
    """Check CUDA availability"""
    print("\nChecking CUDA availability...")
    print("-" * 50)
    
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✓ CUDA is available")
            print(f"  Device: {torch.cuda.get_device_name(0)}")
            print(f"  CUDA Version: {torch.version.cuda}")
        else:
            print("○ CUDA not available - will use CPU (slower)")
        return True
    except Exception as e:
        print(f"✗ Error checking CUDA: {e}")
        return False

def check_project_structure():
    """Check if project structure is correct"""
    print("\nChecking project structure...")
    print("-" * 50)
    
    import os
    required_dirs = ['src']
    required_files = [
        'src/__init__.py',
        'src/model.py',
        'src/train.py',
        'src/attacks.py',
        'src/attributions.py',
        'src/defense.py',
        'src/evaluation.py',
        'src/visualization.py',
        'src/utils.py',
        'main.py',
        'requirements.txt',
    ]
    
    missing = []
    
    for dir_name in required_dirs:
        if os.path.exists(dir_name):
            print(f"✓ Directory: {dir_name}/")
        else:
            print(f"✗ Missing directory: {dir_name}/")
            missing.append(dir_name)
    
    for file_name in required_files:
        if os.path.exists(file_name):
            print(f"✓ File: {file_name}")
        else:
            print(f"✗ Missing file: {file_name}")
            missing.append(file_name)
    
    print("-" * 50)
    
    if missing:
        print(f"\n❌ Missing {len(missing)} item(s)")
        return False
    else:
        print("\n✅ All required files and directories present!")
        return True

def main():
    """Run all checks"""
    print("=" * 70)
    print("SETUP VERIFICATION")
    print("=" * 70)
    print(f"Python Version: {sys.version.split()[0]}\n")
    
    results = []
    
    # Check imports
    results.append(check_imports())
    
    # Check CUDA
    results.append(check_cuda())
    
    # Check structure
    results.append(check_project_structure())
    
    # Final summary
    print("\n" + "=" * 70)
    if all(results[:3]):  # Check imports, CUDA check (always True), and structure
        print("✅ SETUP VERIFICATION PASSED!")
        print("\nYou're ready to run the project!")
        print("\nNext steps:")
        print("  1. Quick test: python quick_start.py")
        print("  2. Full pipeline: python main.py --train_model")
        print("  3. Interactive UI: streamlit run streamlit_app.py")
        return 0
    else:
        print("❌ SETUP VERIFICATION FAILED!")
        print("\nPlease fix the issues above before proceeding.")
        return 1

if __name__ == '__main__':
    sys.exit(main())

