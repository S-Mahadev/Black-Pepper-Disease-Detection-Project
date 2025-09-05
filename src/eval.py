import argparse
import os
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

from .data import LeafImageDataset, build_transforms, _gather_samples


def load_model(weights_path: str):
	ckpt = torch.load(weights_path, map_location='cpu')
	class_to_idx = ckpt['class_to_idx']
	idx_to_class = {v: k for k, v in class_to_idx.items()}
	model = models.resnet18(weights=None)
	in_features = model.fc.in_features
	model.fc = torch.nn.Linear(in_features, len(class_to_idx))
	model.load_state_dict(ckpt['state_dict'])
	model.eval()
	return model, idx_to_class


def build_val_set(data_dir: str, image_size: int = 224):
	paths_by_class, class_to_idx = _gather_samples(data_dir)
	_, val_tf = build_transforms(image_size)
	samples = []
	for cls_name, paths in paths_by_class.items():
		label = class_to_idx[cls_name]
		for p in paths:
			samples.append((p, label))
	return LeafImageDataset(samples, transform=val_tf), class_to_idx


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument('--data_dir', required=True)
	parser.add_argument('--weights', required=True)
	parser.add_argument('--image_size', type=int, default=224)
	parser.add_argument('--out_dir', type=str, default='results')
	args = parser.parse_args()

	os.makedirs(args.out_dir, exist_ok=True)

	dataset, class_to_idx = build_val_set(args.data_dir, args.image_size)
	loader = DataLoader(dataset, batch_size=32, shuffle=False)
	model, idx_to_class = load_model(args.weights)
	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	model.to(device)

	all_preds = []
	all_targets = []
	with torch.no_grad():
		for images, targets in loader:
			images = images.to(device)
			outputs = model(images)
			preds = outputs.argmax(dim=1).cpu().numpy().tolist()
			all_preds.extend(preds)
			all_targets.extend(targets.numpy().tolist())

	labels = list(range(len(class_to_idx)))
	target_names = [idx_to_class[i] for i in labels]
	report = classification_report(all_targets, all_preds, labels=labels, target_names=target_names, digits=4)
	cm = confusion_matrix(all_targets, all_preds, labels=labels)

	with open(os.path.join(args.out_dir, 'classification_report.txt'), 'w') as f:
		f.write(report)
	print(report)

	fig, ax = plt.subplots(figsize=(6, 6))
	im = ax.imshow(cm, cmap='Blues')
	ax.set_xticks(labels)
	ax.set_yticks(labels)
	ax.set_xticklabels(target_names, rotation=45, ha='right')
	ax.set_yticklabels(target_names)
	for i in range(len(labels)):
		for j in range(len(labels)):
			ax.text(j, i, cm[i, j], ha='center', va='center', color='black')
	ax.set_xlabel('Predicted')
	ax.set_ylabel('True')
	fig.colorbar(im, ax=ax)
	plt.tight_layout()
	plt.savefig(os.path.join(args.out_dir, 'confusion_matrix.png'))
	plt.close(fig)


if __name__ == '__main__':
	main()
