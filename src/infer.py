import argparse
import torch
from torchvision import models, transforms
from PIL import Image
import numpy as np
from typing import Dict, Tuple


def load_model(weights_path: str):
	ckpt = torch.load(weights_path, map_location='cpu')
	class_to_idx: Dict[str, int] = ckpt['class_to_idx']
	idx_to_class = {v: k for k, v in class_to_idx.items()}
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


def pesticide_recommendation(disease: str, report_text: str | None = None) -> str:
	# Simple rule-based; attempt to extract hints from report if provided
	recs = {
		'black_pepper_leaf_blight': 'Copper oxychloride 0.3% or Bordeaux mixture; improve aeration; remove infected leaves.',
		'black_pepper_yellow_mottle_virus': 'Rogue infected vines; control vectors (aphids/whiteflies) with imidacloprid; use certified planting material.',
		'black_pepper_healthy': 'No pesticide needed. Maintain sanitation and balanced nutrition.',
	}
	base = recs.get(disease, 'Consult local extension service; apply appropriate fungicide/insecticide based on diagnosis.')
	if report_text:
		lower = report_text.lower()
		if 'copper' in lower and 'blight' in lower and 'leaf' in lower:
			base += ' Report mentions copper-based fungicides for leaf blight.'
		if 'virus' in lower and ('vector' in lower or 'aphid' in lower or 'whitefly' in lower):
			base += ' Report emphasizes vector control for viral issues.'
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


def predict(image_path: str, weights: str, image_size: int = 224, report: str | None = None):
	device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
	model, idx_to_class = load_model(weights)
	model.to(device)
	tf = build_tf(image_size)
	img = Image.open(image_path).convert('RGB')
	severity = estimate_severity(img)
	x = tf(img).unsqueeze(0).to(device)
	with torch.no_grad():
		logits = model(x)
		probs = torch.softmax(logits, dim=1)[0]
		conf, pred_idx = torch.max(probs, dim=0)
	disease = idx_to_class[int(pred_idx.item())]
	report_text = read_pdf_text(report) if report else None
	rec = pesticide_recommendation(disease, report_text)
	survive = survival_rate(disease, severity)
	return {
		'disease': disease,
		'confidence': float(conf.item()),
		'severity': float(severity),
		'survival_rate': float(survive),
		'recommendation': rec,
	}


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument('--image', required=True)
	parser.add_argument('--weights', required=True)
	parser.add_argument('--image_size', type=int, default=224)
	parser.add_argument('--report', type=str, default=None)
	args = parser.parse_args()
	res = predict(args.image, args.weights, args.image_size, args.report)
	print(res)


if __name__ == '__main__':
	main()
