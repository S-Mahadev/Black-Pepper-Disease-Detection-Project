import argparse
import torch
from torchvision import models, transforms
from PIL import Image
import numpy as np
from typing import Dict, Tuple
import timm


def load_model(weights_path: str, model_name: str = "resnet18"):
	ckpt = torch.load(weights_path, map_location='cpu')
	class_to_idx: Dict[str, int] = ckpt['class_to_idx']
	idx_to_class = {v: k for k, v in class_to_idx.items()}
	
	# Determine model architecture from checkpoint
	checkpoint_model_name = ckpt.get('model_name', 'resnet18')
	
	# If requested model doesn't match checkpoint, use checkpoint model
	if model_name != checkpoint_model_name:
		print(f"Warning: Requested model '{model_name}' doesn't match checkpoint model '{checkpoint_model_name}'. Using '{checkpoint_model_name}'.")
		model_name = checkpoint_model_name
	
	# Build the appropriate model
	if model_name.startswith("efficientnet"):
		try:
			model = timm.create_model(model_name, pretrained=False, num_classes=len(class_to_idx))
		except Exception as e:
			raise ValueError(f"Failed to create EfficientNet model '{model_name}': {e}. Only ResNet18 is currently available.")
	elif model_name == "vit":
		try:
			model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=len(class_to_idx))
		except Exception as e:
			raise ValueError(f"Failed to create Vision Transformer model: {e}. Only ResNet18 is currently available.")
	elif model_name == "resnet18":
		model = models.resnet18(weights=None)
		in_features = model.fc.in_features
		model.fc = torch.nn.Linear(in_features, len(class_to_idx))
	else:
		# Fallback to ResNet18
		print(f"Unknown model '{model_name}', falling back to ResNet18")
		model = models.resnet18(weights=None)
		in_features = model.fc.in_features
		model.fc = torch.nn.Linear(in_features, len(class_to_idx))
	
	model.load_state_dict(ckpt['state_dict'])
	model.eval()
	return model, idx_to_class


def build_tf(image_size: int = 224):
	return transforms.Compose([
		transforms.Resize((image_size, image_size)),
		transforms.ToTensor(),
		transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
	])


def estimate_severity(pil_img: Image.Image) -> float:
	# Simple heuristic: proportion of discolored/brownish pixels in HSV
	img = pil_img.convert('RGB').resize((256, 256))
	np_img = np.asarray(img).astype(np.float32) / 255.0
	r, g, b = np_img[..., 0], np_img[..., 1], np_img[..., 2]
	# Brownish/necrosis proxy: high red, low green/blue or low saturation and low value
	brown_mask = (r > 0.4) & (g < 0.5) & (b < 0.5)
	# Yellowing proxy: red and green high, blue lower
	yellow_mask = (r > 0.5) & (g > 0.5) & (b < 0.5)
	mask = brown_mask | yellow_mask
	severity = float(mask.mean())
	return severity


def survival_rate(disease: str, severity: float) -> float:
	# Heuristic mapping: more severe → lower survival
	# Normalize to 0..1 severity, map to survival percentage baseline by disease
	base = {
		'black_pepper_healthy': 0.99,
		'black_pepper_leaf_blight': 0.8,
		'black_pepper_yellow_mottle_virus': 0.7,
	}.get(disease, 0.75)
	# Reduce survival up to 60% based on severity
	return max(0.05, base - 0.6 * severity)


def get_disease_info(disease: str) -> Dict[str, str]:
	"""Get comprehensive information about a disease."""
	disease_info = {
		'black_pepper_healthy': {
			'name': 'Healthy Black Pepper',
			'type': 'Normal',
			'description': 'Plant shows no signs of disease or stress.',
			'symptoms': 'Green, healthy leaves with normal growth patterns.',
			'severity': 'None'
		},
		'black_pepper_anthracnose': {
			'name': 'Anthracnose',
			'type': 'Fungal',
			'description': 'Caused by Colletotrichum species, affects fruits and leaves.',
			'symptoms': 'Dark, sunken lesions on fruits; circular spots on leaves with concentric rings.',
			'severity': 'High'
		},
		'black_pepper_foot_rot': {
			'name': 'Foot Rot/Quick Wilt',
			'type': 'Fungal',
			'description': 'Caused by Phytophthora capsici, affects roots and stems.',
			'symptoms': 'Wilting, yellowing leaves; dark lesions on stems; root rot.',
			'severity': 'Very High'
		},
		'black_pepper_leaf_blight': {
			'name': 'Leaf Blight',
			'type': 'Fungal',
			'description': 'Caused by various fungal pathogens affecting leaves.',
			'symptoms': 'Brown spots on leaves, yellowing, premature leaf drop.',
			'severity': 'Medium'
		},
		'black_pepper_powdery_mildew': {
			'name': 'Powdery Mildew',
			'type': 'Fungal',
			'description': 'Caused by Oidium piperis, affects leaves and stems.',
			'symptoms': 'White powdery coating on leaves, stunted growth.',
			'severity': 'Medium'
		},
		'black_pepper_stem_blight': {
			'name': 'Stem Blight',
			'type': 'Fungal',
			'description': 'Caused by Phytophthora palmivora, affects stems.',
			'symptoms': 'Dark lesions on stems, wilting, plant death.',
			'severity': 'High'
		},
		'black_pepper_root_rot': {
			'name': 'Root Rot',
			'type': 'Fungal',
			'description': 'Caused by Fusarium species, affects root system.',
			'symptoms': 'Yellowing leaves, stunted growth, root discoloration.',
			'severity': 'High'
		},
		'black_pepper_bacterial_leaf_spot': {
			'name': 'Bacterial Leaf Spot',
			'type': 'Bacterial',
			'description': 'Caused by Xanthomonas species, affects leaves.',
			'symptoms': 'Small, water-soaked spots that turn brown or black.',
			'severity': 'Medium'
		},
		'black_pepper_bacterial_wilt': {
			'name': 'Bacterial Wilt',
			'type': 'Bacterial',
			'description': 'Caused by Ralstonia solanacearum, affects vascular system.',
			'symptoms': 'Sudden wilting, yellowing, plant death.',
			'severity': 'Very High'
		},
		'black_pepper_yellow_mottle_virus': {
			'name': 'Yellow Mottle Virus',
			'type': 'Viral',
			'description': 'Viral disease affecting plant growth and yield.',
			'symptoms': 'Yellow mottling on leaves, stunted growth.',
			'severity': 'High'
		},
		'black_pepper_mosaic_virus': {
			'name': 'Mosaic Virus',
			'type': 'Viral',
			'description': 'Viral disease causing mosaic patterns on leaves.',
			'symptoms': 'Mosaic patterns, leaf distortion, reduced yield.',
			'severity': 'Medium'
		},
		'black_pepper_nitrogen_deficiency': {
			'name': 'Nitrogen Deficiency',
			'type': 'Nutritional',
			'description': 'Lack of nitrogen affecting plant growth.',
			'symptoms': 'Yellowing of older leaves, stunted growth.',
			'severity': 'Low'
		},
		'black_pepper_phosphorus_deficiency': {
			'name': 'Phosphorus Deficiency',
			'type': 'Nutritional',
			'description': 'Lack of phosphorus affecting root and flower development.',
			'symptoms': 'Purple tinting on leaves, poor root development.',
			'severity': 'Low'
		},
		'black_pepper_potassium_deficiency': {
			'name': 'Potassium Deficiency',
			'type': 'Nutritional',
			'description': 'Lack of potassium affecting fruit quality.',
			'symptoms': 'Brown leaf edges, poor fruit quality.',
			'severity': 'Low'
		},
		'black_pepper_magnesium_deficiency': {
			'name': 'Magnesium Deficiency',
			'type': 'Nutritional',
			'description': 'Lack of magnesium affecting chlorophyll production.',
			'symptoms': 'Yellowing between leaf veins, leaf drop.',
			'severity': 'Low'
		},
		'black_pepper_iron_deficiency': {
			'name': 'Iron Deficiency',
			'type': 'Nutritional',
			'description': 'Lack of iron affecting chlorophyll production.',
			'symptoms': 'Yellowing of young leaves, stunted growth.',
			'severity': 'Low'
		},
		'black_pepper_sunburn': {
			'name': 'Sunburn',
			'type': 'Environmental',
			'description': 'Damage from excessive sunlight exposure.',
			'symptoms': 'White or brown patches on leaves, leaf death.',
			'severity': 'Low'
		},
		'black_pepper_water_stress': {
			'name': 'Water Stress',
			'type': 'Environmental',
			'description': 'Insufficient or excessive water affecting plant health.',
			'symptoms': 'Wilting, yellowing, poor growth.',
			'severity': 'Medium'
		},
		'black_pepper_salt_toxicity': {
			'name': 'Salt Toxicity',
			'type': 'Environmental',
			'description': 'Excessive salt in soil affecting plant growth.',
			'symptoms': 'Leaf burn, stunted growth, poor yield.',
			'severity': 'Medium'
		}
	}
	
	return disease_info.get(disease, {
		'name': 'Unknown Disease',
		'type': 'Unknown',
		'description': 'Disease not recognized by the system.',
		'symptoms': 'Please consult with a plant pathologist.',
		'severity': 'Unknown'
	})


def pesticide_recommendation(disease: str, report_text: str | None = None) -> str:
	"""Get comprehensive treatment recommendations for diseases."""
	recs = {
		'black_pepper_healthy': 'No treatment needed. Maintain good cultural practices: proper irrigation, balanced nutrition, and regular monitoring.',
		
		# Fungal diseases
		'black_pepper_anthracnose': 'Apply copper-based fungicides (copper oxychloride 0.3%) or mancozeb 0.2%. Remove infected plant parts. Improve air circulation.',
		'black_pepper_foot_rot': 'Apply metalaxyl + mancozeb 0.2% or fosetyl-aluminum. Improve drainage. Remove infected plants immediately.',
		'black_pepper_leaf_blight': 'Apply copper oxychloride 0.3% or Bordeaux mixture. Remove infected leaves. Improve aeration.',
		'black_pepper_powdery_mildew': 'Apply sulfur-based fungicides or myclobutanil. Improve air circulation. Avoid overhead irrigation.',
		'black_pepper_stem_blight': 'Apply metalaxyl or fosetyl-aluminum. Remove infected stems. Improve drainage and aeration.',
		'black_pepper_root_rot': 'Apply carbendazim or thiophanate-methyl. Improve drainage. Use disease-free planting material.',
		
		# Bacterial diseases
		'black_pepper_bacterial_leaf_spot': 'Apply copper-based bactericides. Remove infected leaves. Avoid overhead irrigation.',
		'black_pepper_bacterial_wilt': 'No effective chemical control. Remove infected plants. Use disease-free planting material. Practice crop rotation.',
		'black_pepper_crown_gall': 'Remove infected plants. Use disease-free planting material. Apply biological control agents.',
		'black_pepper_soft_rot': 'Apply copper-based bactericides. Improve drainage. Remove infected plant parts.',
		
		# Viral diseases
		'black_pepper_yellow_mottle_virus': 'No chemical control. Remove infected plants. Control vectors (aphids, whiteflies) with imidacloprid or neonicotinoids.',
		'black_pepper_mosaic_virus': 'No chemical control. Remove infected plants. Control vectors. Use virus-free planting material.',
		'black_pepper_leaf_curl_virus': 'No chemical control. Remove infected plants. Control whiteflies with imidacloprid or pyriproxyfen.',
		'black_pepper_stunt_virus': 'No chemical control. Remove infected plants. Control vectors. Use virus-free planting material.',
		
		# Nutritional disorders
		'black_pepper_nitrogen_deficiency': 'Apply nitrogen fertilizer (urea 0.5% or ammonium sulfate). Improve soil organic matter.',
		'black_pepper_phosphorus_deficiency': 'Apply phosphorus fertilizer (superphosphate or DAP). Adjust soil pH to 6.0-7.0.',
		'black_pepper_potassium_deficiency': 'Apply potassium fertilizer (muriate of potash 0.5%). Improve soil drainage.',
		'black_pepper_magnesium_deficiency': 'Apply magnesium sulfate (Epsom salt) 0.2% or dolomitic lime. Foliar spray with MgSO4.',
		'black_pepper_iron_deficiency': 'Apply iron chelates or ferrous sulfate. Adjust soil pH. Improve drainage.',
		
		# Environmental disorders
		'black_pepper_sunburn': 'Provide shade during peak sunlight hours. Use shade nets (30-50% shade). Gradual acclimatization.',
		'black_pepper_water_stress': 'Adjust irrigation schedule. Ensure proper drainage. Mulch to retain moisture.',
		'black_pepper_salt_toxicity': 'Leach soil with excess water. Apply gypsum. Use salt-tolerant varieties.',
	}
	
	base = recs.get(disease, 'Consult with a local agricultural extension officer or plant pathologist for specific recommendations.')
	
	if report_text:
		lower = report_text.lower()
		if 'copper' in lower and 'blight' in lower:
			base += ' Report confirms copper-based fungicides for blight diseases.'
		if 'virus' in lower and ('vector' in lower or 'aphid' in lower):
			base += ' Report emphasizes vector control for viral diseases.'
		if 'nutrition' in lower or 'fertilizer' in lower:
			base += ' Report mentions nutritional management strategies.'
	
	return base


def read_pdf_text(pdf_path: str) -> str | None:
	try:
		import pdfplumber
		text_parts = []
		with pdfplumber.open(pdf_path) as pdf:
			for page in pdf.pages:
				text_parts.append(page.extract_text() or '')
		return '\n'.join(text_parts)
	except Exception:
		return None


def predict(image_path: str, weights: str, image_size: int = 224, report: str | None = None, model_name: str = "efficientnet_b0"):
	device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
	model, idx_to_class = load_model(weights, model_name)
	model.to(device)
	tf = build_tf(image_size)
	img = Image.open(image_path).convert('RGB')
	severity = estimate_severity(img)
	x = tf(img).unsqueeze(0).to(device)
	
	with torch.no_grad():
		logits = model(x)
		probs = torch.softmax(logits, dim=1)[0]
		conf, pred_idx = torch.max(probs, dim=0)
		
		# Get top 3 predictions
		top3_probs, top3_indices = torch.topk(probs, 3)
		top3_diseases = [idx_to_class[int(idx.item())] for idx in top3_indices]
		top3_confidences = [float(prob.item()) for prob in top3_probs]
	
	disease = idx_to_class[int(pred_idx.item())]
	disease_info = get_disease_info(disease)
	report_text = read_pdf_text(report) if report else None
	rec = pesticide_recommendation(disease, report_text)
	survive = survival_rate(disease, severity)
	
	return {
		'disease': disease,
		'disease_name': disease_info['name'],
		'disease_type': disease_info['type'],
		'description': disease_info['description'],
		'symptoms': disease_info['symptoms'],
		'severity_level': disease_info['severity'],
		'confidence': float(conf.item()),
		'severity_score': float(severity),
		'survival_rate': float(survive),
		'recommendation': rec,
		'top3_predictions': [
			{'disease': d, 'confidence': c} 
			for d, c in zip(top3_diseases, top3_confidences)
		]
	}


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument('--image', required=True)
	parser.add_argument('--weights', required=True)
	parser.add_argument('--image_size', type=int, default=224)
	parser.add_argument('--report', type=str, default=None)
	parser.add_argument('--model_name', type=str, default='efficientnet_b0', 
		choices=['efficientnet_b0', 'efficientnet_b1', 'efficientnet_b2', 'resnet18', 'vit'],
		help='Model architecture to use')
	args = parser.parse_args()
	res = predict(args.image, args.weights, args.image_size, args.report, args.model_name)
	print(res)


if __name__ == '__main__':
	main()
