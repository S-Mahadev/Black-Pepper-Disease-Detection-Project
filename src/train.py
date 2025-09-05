import os
import argparse
from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models
from tqdm import tqdm

from .data import build_datasets


def build_model(num_classes: int, use_pretrained: bool = True) -> nn.Module:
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


def save_checkpoint(model, class_to_idx: Dict[str, int], path: str):
	ckpt = {
		'state_dict': model.state_dict(),
		'class_to_idx': class_to_idx,
	}
	os.makedirs(os.path.dirname(path), exist_ok=True)
	torch.save(ckpt, path)


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument('--data_dir', type=str, required=True, help='Directory containing class subfolders')
	parser.add_argument('--output', type=str, default='models/resnet18.pt')
	parser.add_argument('--epochs', type=int, default=25)
	parser.add_argument('--batch_size', type=int, default=32)
	parser.add_argument('--lr', type=float, default=1e-3)
	parser.add_argument('--image_size', type=int, default=224)
	parser.add_argument('--val_ratio', type=float, default=0.2)
	parser.add_argument('--no_pretrained', dest='pretrained', action='store_false', help='Disable downloading pretrained weights')
	parser.set_defaults(pretrained=True)
	args = parser.parse_args()

	device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
	train_set, val_set, class_to_idx = build_datasets(args.data_dir, args.image_size, args.val_ratio)

	model = build_model(num_classes=len(class_to_idx), use_pretrained=args.pretrained)
	model.to(device)
	criterion = nn.CrossEntropyLoss()
	optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
	scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
	scaler = torch.cuda.amp.GradScaler(enabled=(device.type == 'cuda'))

	train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=2)
	val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=2)

	best_val_acc = 0.0
	best_epoch = 0
	patience = 7
	for epoch in range(1, args.epochs + 1):
		train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
		val_loss, val_acc = evaluate(model, val_loader, criterion, device)
		scheduler.step()
		print(f"Epoch {epoch}: train_loss={train_loss:.4f} train_acc={train_acc:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
		if val_acc > best_val_acc:
			best_val_acc = val_acc
			best_epoch = epoch
			save_checkpoint(model, class_to_idx, args.output)
			print(f"Saved checkpoint to {args.output}")
		elif epoch - best_epoch >= patience:
			print("Early stopping due to no improvement.")
			break

	print(f"Best val acc: {best_val_acc:.4f}")


if __name__ == '__main__':
	main()
