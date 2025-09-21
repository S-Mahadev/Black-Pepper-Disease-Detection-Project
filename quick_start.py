#!/usr/bin/env python3
"""
Quick Start Script for Comprehensive Black Pepper Disease Detection
This script helps you get started with the enhanced disease detection system.
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path

def check_requirements():
    """Check if all requirements are installed."""
    try:
        import torch
        import torchvision
        import timm
        import fastapi
        print("✓ All required packages are installed")
        return True
    except ImportError as e:
        print(f"✗ Missing package: {e}")
        print("Please run: pip install -r requirements.txt")
        return False

def create_sample_dataset_structure():
    """Create sample dataset structure with placeholder folders."""
    dataset_dir = Path("dataset")
    dataset_dir.mkdir(exist_ok=True)
    
    # Create folders for all supported diseases
    disease_folders = [
        "black_pepper_healthy",
        "black_pepper_anthracnose",
        "black_pepper_foot_rot",
        "black_pepper_leaf_blight",
        "black_pepper_powdery_mildew",
        "black_pepper_stem_blight",
        "black_pepper_root_rot",
        "black_pepper_cercospora_leaf_spot",
        "black_pepper_alternaria_leaf_spot",
        "black_pepper_rust",
        "black_pepper_black_spot",
        "black_pepper_bacterial_leaf_spot",
        "black_pepper_bacterial_wilt",
        "black_pepper_crown_gall",
        "black_pepper_soft_rot",
        "black_pepper_yellow_mottle_virus",
        "black_pepper_mosaic_virus",
        "black_pepper_leaf_curl_virus",
        "black_pepper_stunt_virus",
        "black_pepper_nitrogen_deficiency",
        "black_pepper_phosphorus_deficiency",
        "black_pepper_potassium_deficiency",
        "black_pepper_magnesium_deficiency",
        "black_pepper_iron_deficiency",
        "black_pepper_sunburn",
        "black_pepper_water_stress",
        "black_pepper_salt_toxicity"
    ]
    
    for folder in disease_folders:
        folder_path = dataset_dir / folder
        folder_path.mkdir(exist_ok=True)
        # Create a placeholder README in each folder
        readme_path = folder_path / "README.txt"
        if not readme_path.exists():
            with open(readme_path, 'w') as f:
                f.write(f"Place your {folder.replace('black_pepper_', '').replace('_', ' ')} images here.\n")
                f.write("Supported formats: JPG, PNG, BMP, TIF, WEBP\n")
                f.write("Recommended: 500+ images per disease class\n")
    
    print(f"✓ Created dataset structure with {len(disease_folders)} disease folders")
    print(f"  Dataset directory: {dataset_dir.absolute()}")
    return True

def train_sample_model():
    """Train a sample model with the existing data."""
    print("\n🚀 Starting model training...")
    print("This will train an EfficientNet-B0 model on your dataset.")
    print("Training may take 1-4 hours depending on your hardware.\n")
    
    cmd = [
        sys.executable, "-m", "src.train",
        "--data_dir", "dataset",
        "--output", "models/efficientnet_b0.pt",
        "--model", "efficientnet_b0",
        "--epochs", "25",
        "--batch_size", "32",
        "--class_weights"
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print("✓ Model training completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Training failed: {e}")
        return False

def start_web_app():
    """Start the web application."""
    print("\n🌐 Starting web application...")
    print("The web app will be available at: http://localhost:8000")
    print("Press Ctrl+C to stop the server.\n")
    
    cmd = [sys.executable, "-m", "uvicorn", "src.web.app:app", "--reload", "--host", "0.0.0.0", "--port", "8000"]
    
    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        print("\n✓ Web application stopped")
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to start web app: {e}")

def show_usage_examples():
    """Show usage examples."""
    print("\n📚 Usage Examples:")
    print("=" * 50)
    
    print("\n1. Single Image Prediction:")
    print("   python -m src.infer --image path/to/image.jpg --weights models/efficientnet_b0.pt")
    
    print("\n2. Batch Processing:")
    print("   python -m src.batch_infer --images_dir dataset/test --weights models/efficientnet_b0.pt --out results.csv")
    
    print("\n3. Training with Different Models:")
    print("   python -m src.train --data_dir dataset --model efficientnet_b1 --epochs 50")
    print("   python -m src.train --data_dir dataset --model vit --epochs 100")
    
    print("\n4. Web Application:")
    print("   python -m uvicorn src.web.app:app --reload")
    
    print("\n5. API Usage:")
    print("   curl -X POST -F 'file=@image.jpg' http://localhost:8000/api/predict")

def main():
    parser = argparse.ArgumentParser(description="Quick Start for Black Pepper Disease Detection")
    parser.add_argument("--setup", action="store_true", help="Setup dataset structure")
    parser.add_argument("--train", action="store_true", help="Train a sample model")
    parser.add_argument("--web", action="store_true", help="Start web application")
    parser.add_argument("--examples", action="store_true", help="Show usage examples")
    parser.add_argument("--all", action="store_true", help="Run complete setup")
    
    args = parser.parse_args()
    
    print("🌶️  Comprehensive Black Pepper Disease Detection System")
    print("=" * 60)
    
    if not check_requirements():
        return
    
    if args.setup or args.all:
        create_sample_dataset_structure()
    
    if args.train or args.all:
        if not Path("dataset").exists():
            print("✗ Dataset directory not found. Run with --setup first.")
            return
        train_sample_model()
    
    if args.web or args.all:
        start_web_app()
    
    if args.examples or (not any([args.setup, args.train, args.web, args.all])):
        show_usage_examples()
    
    if not any([args.setup, args.train, args.web, args.examples, args.all]):
        print("\n🎯 Quick Start Options:")
        print("  --setup     Create dataset structure")
        print("  --train     Train a sample model")
        print("  --web       Start web application")
        print("  --examples  Show usage examples")
        print("  --all       Run complete setup")
        print("\nFor more information, see COMPREHENSIVE_DISEASE_DETECTION.md")

if __name__ == "__main__":
    main()

