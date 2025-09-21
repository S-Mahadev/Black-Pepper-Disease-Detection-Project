import os
import argparse
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models
from tqdm import tqdm
import timm  # For EfficientNet and other advanced models

from .data import build_datasets


def build_model(num_classes: int, model_name: str = "efficientnet_b0", use_pretrained: bool = True) -> nn.Module:
	"""
	Build a model for black pepper disease classification.
	
	Args:
		num_classes: Number of disease classes
		model_name: Model architecture to use
		use_pretrained: Whether to use pretrained weights
	"""
	if model_name.startswith("efficientnet"):
		# Use EfficientNet for better performance with many classes
		try:
			model = timm.create_model(model_name, pretrained=use_pretrained, num_classes=num_classes)
		except Exception as e:
			print(f"Warning: failed to load {model_name} ({e}). Falling back to ResNet18.")
			model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if use_pretrained else None)
			in_features = model.fc.in_features
			model.fc = nn.Linear(in_features, num_classes)
	elif model_name == "resnet18":
		# Fallback to ResNet18
		if use_pretrained:
			try:
				model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
			except Exception as e:
				print(f"Warning: failed to load pretrained weights ({e}). Falling back to randomly initialized weights.")
				model = models.resnet18(weights=None)
		else:
			model = models.resnet18(weights=None)
		in_features = model.fc.in_features
		model.fc = nn.Linear(in_features, num_classes)
	elif model_name == "vit":
		# Vision Transformer for very large datasets
		try:
			model = timm.create_model("vit_base_patch16_224", pretrained=use_pretrained, num_classes=num_classes)
		except Exception as e:
			print(f"Warning: failed to load ViT ({e}). Falling back to EfficientNet.")
			model = timm.create_model("efficientnet_b0", pretrained=use_pretrained, num_classes=num_classes)
	else:
		raise ValueError(f"Unsupported model: {model_name}")
	
	return model


def train_one_epoch(model, loader, criterion, optimizer, device, scaler):
	model.train()
	running_loss = 0.0
	running_correct = 0
	total = 0
	for images, targets in tqdm(loader, desc="train", leave=False):
		images = images.to(device)
		targets = targets.to(device)
		optimizer.zero_grad(set_to_none=True)
		with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
			outputs = model(images)
			loss = criterion(outputs, targets)
		scaler.scale(loss).backward()
		scaler.step(optimizer)
		scaler.update()
		running_loss += loss.item() * images.size(0)
		preds = outputs.argmax(dim=1)
		running_correct += (preds == targets).sum().item()
		total += images.size(0)
	return running_loss / total, running_correct / total


def evaluate(model, loader, criterion, device):
	model.eval()
	running_loss = 0.0
	running_correct = 0
	total = 0
	with torch.no_grad():
		for images, targets in tqdm(loader, desc="val", leave=False):
			images = images.to(device)
			targets = targets.to(device)
			outputs = model(images)
			loss = criterion(outputs, targets)
			running_loss += loss.item() * images.size(0)
			preds = outputs.argmax(dim=1)
			running_correct += (preds == targets).sum().item()
			total += images.size(0)
	return running_loss / total, running_correct / total


def save_checkpoint(model, class_to_idx: Dict[str, int], path: str, model_name: str = "efficientnet_b0"):
	ckpt = {
		'state_dict': model.state_dict(),
		'class_to_idx': class_to_idx,
		'model_name': model_name,
	}
	os.makedirs(os.path.dirname(path), exist_ok=True)
	torch.save(ckpt, path)


def main():
	parser = argparse.ArgumentParser(description='Train black pepper disease classification model')
	parser.add_argument('--data_dir', type=str, required=True, help='Directory containing class subfolders')
	parser.add_argument('--output', type=str, default='models/efficientnet_b0.pt', help='Output model path')
	parser.add_argument('--model', type=str, default='efficientnet_b0', 
		choices=['efficientnet_b0', 'efficientnet_b1', 'efficientnet_b2', 'resnet18', 'vit'],
		help='Model architecture to use')
	parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
	parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
	parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
	parser.add_argument('--image_size', type=int, default=224, help='Input image size')
	parser.add_argument('--val_ratio', type=float, default=0.2, help='Validation split ratio')
	parser.add_argument('--patience', type=int, default=10, help='Early stopping patience')
	parser.add_argument('--no_pretrained', dest='pretrained', action='store_false', help='Disable pretrained weights')
	parser.add_argument('--class_weights', action='store_true', help='Use class weights for imbalanced data')
	parser.set_defaults(pretrained=True)
	args = parser.parse_args()

	device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
	print(f"Using device: {device}")
	
	# Build datasets
	train_set, val_set, class_to_idx = build_datasets(args.data_dir, args.image_size, args.val_ratio)
	print(f"Found {len(class_to_idx)} classes: {list(class_to_idx.keys())}")
	print(f"Training samples: {len(train_set)}, Validation samples: {len(val_set)}")

	# Build model
	model = build_model(num_classes=len(class_to_idx), model_name=args.model, use_pretrained=args.pretrained)
	model.to(device)
	print(f"Model: {args.model}, Parameters: {sum(p.numel() for p in model.parameters()):,}")
	
	# Setup loss function with class weights if needed
	if args.class_weights:
		# Calculate class weights for imbalanced data
		class_counts = {}
		for _, label in train_set.samples:
			class_counts[label] = class_counts.get(label, 0) + 1
		total_samples = sum(class_counts.values())
		class_weights = [total_samples / (len(class_counts) * class_counts[i]) for i in range(len(class_counts))]
		class_weights = torch.FloatTensor(class_weights).to(device)
		criterion = nn.CrossEntropyLoss(weight=class_weights)
		print(f"Using class weights: {class_weights.cpu().numpy()}")
	else:
		criterion = nn.CrossEntropyLoss()
	
	# Setup optimizer and scheduler
	optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
	scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
	scaler = torch.cuda.amp.GradScaler(enabled=(device.type == 'cuda'))

	# Data loaders
	train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
	val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

	# Training loop
	best_val_acc = 0.0
	best_epoch = 0
	print(f"\nStarting training for {args.epochs} epochs...")
	print("=" * 60)
	
	for epoch in range(1, args.epochs + 1):
		train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
		val_loss, val_acc = evaluate(model, val_loader, criterion, device)
		scheduler.step()
		
		print(f"Epoch {epoch:3d}/{args.epochs}: "
		      f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
		      f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
		      f"lr={optimizer.param_groups[0]['lr']:.6f}")
		
		if val_acc > best_val_acc:
			best_val_acc = val_acc
			best_epoch = epoch
			save_checkpoint(model, class_to_idx, args.output, args.model)
			print(f"  ✓ New best model saved to {args.output}")
		elif epoch - best_epoch >= args.patience:
			print(f"  ⚠ Early stopping after {epoch} epochs (no improvement for {args.patience} epochs)")
			break

	print("=" * 60)
	print(f"Training completed!")
	print(f"Best validation accuracy: {best_val_acc:.4f} at epoch {best_epoch}")
	print(f"Final model saved to: {args.output}")


if __name__ == '__main__':
	main()
