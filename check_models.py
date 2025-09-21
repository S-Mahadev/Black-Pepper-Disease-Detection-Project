#!/usr/bin/env python3
"""
Check available models and their status
"""

import os
import torch
from pathlib import Path

def check_models():
    """Check which models are available and their status."""
    models_dir = Path("models")
    
    print("🔍 Checking Available Models")
    print("=" * 40)
    
    if not models_dir.exists():
        print("❌ Models directory not found")
        return
    
    available_models = []
    
    # Check for ResNet18
    resnet18_path = models_dir / "resnet18.pt"
    if resnet18_path.exists():
        try:
            ckpt = torch.load(resnet18_path, map_location='cpu')
            class_count = len(ckpt.get('class_to_idx', {}))
            model_name = ckpt.get('model_name', 'Unknown')
            available_models.append({
                'name': 'ResNet18',
                'file': 'resnet18.pt',
                'classes': class_count,
                'trained_model': model_name,
                'status': '✅ Available'
            })
        except Exception as e:
            print(f"❌ ResNet18 model corrupted: {e}")
    else:
        available_models.append({
            'name': 'ResNet18',
            'file': 'resnet18.pt',
            'classes': 0,
            'trained_model': 'None',
            'status': '❌ Not Found'
        })
    
    # Check for EfficientNet models
    efficientnet_models = ['efficientnet_b0.pt', 'efficientnet_b1.pt', 'efficientnet_b2.pt']
    for model_file in efficientnet_models:
        model_path = models_dir / model_file
        if model_path.exists():
            try:
                ckpt = torch.load(model_path, map_location='cpu')
                class_count = len(ckpt.get('class_to_idx', {}))
                model_name = ckpt.get('model_name', 'Unknown')
                available_models.append({
                    'name': model_file.replace('.pt', '').replace('_', '-').upper(),
                    'file': model_file,
                    'classes': class_count,
                    'trained_model': model_name,
                    'status': '✅ Available'
                })
            except Exception as e:
                print(f"❌ {model_file} corrupted: {e}")
        else:
            available_models.append({
                'name': model_file.replace('.pt', '').replace('_', '-').upper(),
                'file': model_file,
                'classes': 0,
                'trained_model': 'None',
                'status': '❌ Not Found'
            })
    
    # Check for Vision Transformer
    vit_path = models_dir / "vit.pt"
    if vit_path.exists():
        try:
            ckpt = torch.load(vit_path, map_location='cpu')
            class_count = len(ckpt.get('class_to_idx', {}))
            model_name = ckpt.get('model_name', 'Unknown')
            available_models.append({
                'name': 'Vision Transformer',
                'file': 'vit.pt',
                'classes': class_count,
                'trained_model': model_name,
                'status': '✅ Available'
            })
        except Exception as e:
            print(f"❌ ViT model corrupted: {e}")
    else:
        available_models.append({
            'name': 'Vision Transformer',
            'file': 'vit.pt',
            'classes': 0,
            'trained_model': 'None',
            'status': '❌ Not Found'
        })
    
    # Display results
    print("\n📊 Model Status:")
    print("-" * 80)
    print(f"{'Model':<20} {'File':<20} {'Classes':<8} {'Trained As':<15} {'Status'}")
    print("-" * 80)
    
    for model in available_models:
        print(f"{model['name']:<20} {model['file']:<20} {model['classes']:<8} {model['trained_model']:<15} {model['status']}")
    
    print("\n🎯 Recommendations:")
    print("-" * 40)
    
    available_count = sum(1 for m in available_models if m['status'] == '✅ Available')
    
    if available_count == 0:
        print("❌ No models available. Train a model first:")
        print("   python -m src.train --data_dir dataset --output models/resnet18.pt --model resnet18 --epochs 25")
    elif available_count == 1:
        available_model = next(m for m in available_models if m['status'] == '✅ Available')
        print(f"✅ Use {available_model['name']} for predictions:")
        print(f"   python -m src.infer --image path/to/image.jpg --weights models/{available_model['file']} --model_name {available_model['file'].replace('.pt', '')}")
        print(f"   Web app: http://127.0.0.1:8000 (select {available_model['name']} in dropdown)")
    else:
        print(f"✅ {available_count} models available. Choose based on your needs:")
        for model in available_models:
            if model['status'] == '✅ Available':
                print(f"   - {model['name']}: {model['classes']} classes, trained as {model['trained_model']}")
    
    print("\n🌐 Web Application:")
    print("   Start: python -m uvicorn src.web.app:app --reload")
    print("   URL: http://127.0.0.1:8000")
    print("   Note: Select the correct model in the dropdown menu")

if __name__ == "__main__":
    check_models()

