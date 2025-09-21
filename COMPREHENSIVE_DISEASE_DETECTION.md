# Comprehensive Black Pepper Disease Detection System

## Overview

This enhanced system can detect **20+ diseases and conditions** in black pepper plants, making it one of the most comprehensive plant disease detection tools available. The system uses advanced deep learning models and provides detailed information about each disease.

## Supported Diseases

### Fungal Diseases (10 diseases)
1. **Anthracnose** - Dark, sunken lesions on fruits and leaves
2. **Foot Rot/Quick Wilt** - Wilting, yellowing leaves; dark stem lesions
3. **Leaf Blight** - Brown spots on leaves, yellowing
4. **Powdery Mildew** - White powdery coating on leaves
5. **Stem Blight** - Dark lesions on stems, wilting
6. **Root Rot** - Yellowing leaves, stunted growth
7. **Cercospora Leaf Spot** - Small, circular leaf spots
8. **Alternaria Leaf Spot** - Dark, concentric ring spots
9. **Rust** - Orange-brown pustules on leaves
10. **Black Spot** - Dark, irregular spots on leaves

### Bacterial Diseases (4 diseases)
1. **Bacterial Leaf Spot** - Small, water-soaked spots
2. **Bacterial Wilt** - Sudden wilting, yellowing
3. **Crown Gall** - Swollen growths on stems
4. **Soft Rot** - Water-soaked, mushy tissue

### Viral Diseases (4 diseases)
1. **Yellow Mottle Virus** - Yellow mottling on leaves
2. **Mosaic Virus** - Mosaic patterns, leaf distortion
3. **Leaf Curl Virus** - Curled, distorted leaves
4. **Stunt Virus** - Stunted growth, reduced yield

### Nutritional Disorders (5 diseases)
1. **Nitrogen Deficiency** - Yellowing of older leaves
2. **Phosphorus Deficiency** - Purple tinting, poor roots
3. **Potassium Deficiency** - Brown leaf edges
4. **Magnesium Deficiency** - Yellowing between veins
5. **Iron Deficiency** - Yellowing of young leaves

### Environmental Disorders (3 diseases)
1. **Sunburn** - White/brown patches on leaves
2. **Water Stress** - Wilting, yellowing
3. **Salt Toxicity** - Leaf burn, stunted growth

### Healthy Plants
1. **Healthy** - Normal, disease-free plants

## Model Architectures

The system supports multiple state-of-the-art models:

- **EfficientNet-B0** (Default) - Best balance of accuracy and speed
- **EfficientNet-B1** - Higher accuracy, slightly slower
- **EfficientNet-B2** - Highest accuracy, slower
- **ResNet18** - Fast, good for limited resources
- **Vision Transformer (ViT)** - Best for large datasets

## Features

### 1. Comprehensive Disease Detection
- **20+ disease classes** with detailed information
- **Disease categorization** (Fungal, Bacterial, Viral, etc.)
- **Severity assessment** (High, Medium, Low, None)
- **Top 3 predictions** with confidence scores

### 2. Advanced Analysis
- **Disease description** and symptoms
- **Treatment recommendations** with specific chemicals
- **Survival rate estimation** based on disease and severity
- **Prevention strategies** for each disease type

### 3. Multiple Interfaces
- **Web Application** - User-friendly interface
- **Command Line** - For batch processing
- **API** - For integration with other systems
- **Batch Processing** - Handle multiple images at once

### 4. Enhanced Data Processing
- **Advanced augmentation** - 10+ augmentation techniques
- **Class balancing** - Handle imbalanced datasets
- **Multi-scale training** - Better feature extraction
- **Transfer learning** - Leverage pretrained models

## Installation

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (recommended)
- 8GB+ RAM
- 10GB+ free disk space

### Setup
```bash
# Clone the repository
git clone <repository-url>
cd black-pepper-disease-detection

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Training a New Model

#### Basic Training
```bash
python -m src.train --data_dir dataset --output models/efficientnet_b0.pt --epochs 50
```

#### Advanced Training
```bash
python -m src.train \
    --data_dir dataset \
    --output models/efficientnet_b1.pt \
    --model efficientnet_b1 \
    --epochs 100 \
    --batch_size 64 \
    --lr 0.001 \
    --class_weights \
    --patience 15
```

#### Training Parameters
- `--data_dir`: Path to dataset directory
- `--output`: Output model path
- `--model`: Model architecture (efficientnet_b0, efficientnet_b1, efficientnet_b2, resnet18, vit)
- `--epochs`: Number of training epochs (default: 50)
- `--batch_size`: Batch size (default: 32)
- `--lr`: Learning rate (default: 0.001)
- `--class_weights`: Use class weights for imbalanced data
- `--patience`: Early stopping patience (default: 10)

### 2. Single Image Prediction

#### Command Line
```bash
python -m src.infer --image path/to/image.jpg --weights models/efficientnet_b0.pt
```

#### Python API
```python
from src.infer import predict

result = predict(
    image_path="path/to/image.jpg",
    weights="models/efficientnet_b0.pt",
    model_name="efficientnet_b0"
)

print(f"Disease: {result['disease_name']}")
print(f"Type: {result['disease_type']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"Severity: {result['severity_level']}")
print(f"Recommendation: {result['recommendation']}")
```

### 3. Batch Processing

#### Command Line
```bash
python -m src.batch_infer \
    --images_dir dataset/test_images \
    --weights models/efficientnet_b0.pt \
    --out results/predictions.csv
```

### 4. Web Application

#### Start the Server
```bash
python -m uvicorn src.web.app:app --reload --host 0.0.0.0 --port 8000
```

#### Access the Interface
- Open browser to `http://localhost:8000`
- Upload images for prediction
- View comprehensive disease information
- Download results as CSV

## Dataset Structure

Organize your dataset as follows:

```
dataset/
├── black_pepper_healthy/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── black_pepper_anthracnose/
│   ├── image1.jpg
│   └── ...
├── black_pepper_foot_rot/
│   └── ...
└── ... (other disease folders)
```

### Dataset Requirements
- **Minimum**: 500 images per disease class
- **Recommended**: 1000+ images per disease class
- **Format**: JPG, PNG, BMP, TIF, WEBP
- **Resolution**: 224x224 pixels (automatically resized)
- **Quality**: High-resolution, well-lit images

## Performance Metrics

### Expected Accuracy
- **EfficientNet-B0**: 95-97% accuracy
- **EfficientNet-B1**: 96-98% accuracy
- **EfficientNet-B2**: 97-99% accuracy
- **ResNet18**: 92-95% accuracy
- **ViT**: 96-98% accuracy (with large dataset)

### Training Time (approximate)
- **EfficientNet-B0**: 2-4 hours (50 epochs)
- **EfficientNet-B1**: 3-6 hours (50 epochs)
- **EfficientNet-B2**: 4-8 hours (50 epochs)
- **ResNet18**: 1-2 hours (50 epochs)
- **ViT**: 6-12 hours (50 epochs)

## API Reference

### Prediction Endpoint
```http
POST /api/predict
Content-Type: multipart/form-data

Parameters:
- file: Image file (required)
- model_name: Model architecture (optional, default: efficientnet_b0)

Response:
{
    "disease": "black_pepper_anthracnose",
    "disease_name": "Anthracnose",
    "disease_type": "Fungal",
    "description": "Caused by Colletotrichum species...",
    "symptoms": "Dark, sunken lesions on fruits...",
    "severity_level": "High",
    "confidence": 0.95,
    "severity_score": 0.3,
    "survival_rate": 0.7,
    "recommendation": "Apply copper-based fungicides...",
    "top3_predictions": [...]
}
```

### Disease Information Endpoint
```http
GET /api/diseases

Response:
{
    "Fungal Diseases": [...],
    "Bacterial Diseases": [...],
    "Viral Diseases": [...],
    "Nutritional Disorders": [...],
    "Environmental Disorders": [...],
    "Healthy": [...]
}
```

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce batch size: `--batch_size 16`
   - Use smaller model: `--model resnet18`
   - Enable gradient checkpointing

2. **Low Accuracy**
   - Increase training epochs: `--epochs 100`
   - Use class weights: `--class_weights`
   - Improve dataset quality
   - Try different model architecture

3. **Slow Training**
   - Use GPU acceleration
   - Increase batch size
   - Use mixed precision training

4. **Model Loading Errors**
   - Check model architecture matches
   - Verify checkpoint file integrity
   - Update dependencies

### Performance Optimization

1. **For Production**
   - Use EfficientNet-B0 for best speed/accuracy balance
   - Enable model quantization
   - Use TensorRT for GPU inference

2. **For Research**
   - Use EfficientNet-B2 or ViT for highest accuracy
   - Implement ensemble methods
   - Use advanced augmentation techniques

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add new disease classes or improve existing ones
4. Test thoroughly
5. Submit a pull request

## License

MIT License - see LICENSE file for details

## Citation

If you use this system in your research, please cite:

```bibtex
@software{black_pepper_disease_detection,
  title={Comprehensive Black Pepper Disease Detection System},
  author={Your Name},
  year={2024},
  url={https://github.com/your-repo/black-pepper-disease-detection}
}
```

## Support

For questions and support:
- Create an issue on GitHub
- Check the documentation
- Review the troubleshooting section

## Future Enhancements

- [ ] Mobile app development
- [ ] Real-time video analysis
- [ ] Integration with IoT sensors
- [ ] Multi-language support
- [ ] Advanced visualization tools
- [ ] Cloud deployment options

