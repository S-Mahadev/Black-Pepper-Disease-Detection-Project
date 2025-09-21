## Comprehensive Black Pepper Disease Detection System

This advanced toolkit provides:
- **20+ Disease Detection** - Comprehensive coverage of fungal, bacterial, viral, nutritional, and environmental disorders
- **Multiple Model Architectures** - EfficientNet, ResNet, Vision Transformer support
- **Advanced Analysis** - Disease classification, severity estimation, survival rate prediction
- **Treatment Recommendations** - Detailed pesticide and treatment suggestions
- **Web Interface** - User-friendly web application with comprehensive disease information
- **Batch Processing** - Handle multiple images efficiently
- **API Integration** - RESTful API for system integration

### Supported Diseases (20+ Classes)

**Fungal Diseases:** Anthracnose, Foot Rot, Leaf Blight, Powdery Mildew, Stem Blight, Root Rot, Cercospora Leaf Spot, Alternaria Leaf Spot, Rust, Black Spot

**Bacterial Diseases:** Bacterial Leaf Spot, Bacterial Wilt, Crown Gall, Soft Rot

**Viral Diseases:** Yellow Mottle Virus, Mosaic Virus, Leaf Curl Virus, Stunt Virus

**Nutritional Disorders:** Nitrogen, Phosphorus, Potassium, Magnesium, Iron Deficiencies

**Environmental Disorders:** Sunburn, Water Stress, Salt Toxicity

**Healthy Plants:** Disease-free plants

## Quick Start

### 1. Installation
```bash
# Clone and setup
git clone <repository-url>
cd black-pepper-disease-detection
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Quick setup (creates dataset structure)
python quick_start.py --setup
```

### 2. Training
```bash
# Basic training with EfficientNet-B0
python -m src.train --data_dir dataset --output models/efficientnet_b0.pt --epochs 50

# Advanced training with class weights
python -m src.train --data_dir dataset --model efficientnet_b1 --epochs 100 --class_weights
```

### 3. Prediction
```bash
# Single image
python -m src.infer --image path/to/image.jpg --weights models/efficientnet_b0.pt

# Batch processing
python -m src.batch_infer --images_dir dataset/test --weights models/efficientnet_b0.pt --out results.csv
```

### 4. Web Application
```bash
# Start web app
python -m uvicorn src.web.app:app --reload
# Open http://localhost:8000
```

## Model Architectures

- **EfficientNet-B0** (Default) - Best speed/accuracy balance
- **EfficientNet-B1/B2** - Higher accuracy
- **ResNet18** - Fast, resource-efficient
- **Vision Transformer** - Best for large datasets

## Features

- **20+ Disease Classes** - Comprehensive coverage
- **Multiple Models** - Choose the best for your needs
- **Web Interface** - User-friendly prediction interface
- **Batch Processing** - Handle multiple images
- **API Integration** - RESTful API endpoints
- **Detailed Reports** - Disease information and recommendations

## Documentation

For detailed documentation, see [COMPREHENSIVE_DISEASE_DETECTION.md](COMPREHENSIVE_DISEASE_DETECTION.md)

## License
MIT
