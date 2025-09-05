import os
from typing import Tuple, List, Dict, Optional

import torch
from torch.utils.data import Dataset, random_split
from torchvision import transforms
from PIL import Image


VALID_CLASS_DIRS = {
	"black_pepper_healthy",
	"black_pepper_leaf_blight",
	"black_pepper_yellow_mottle_virus",
}

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class LeafImageDataset(Dataset):
	def __init__(self, samples: List[Tuple[str, int]], transform: Optional[transforms.Compose] = None):
		self.samples = samples
		self.transform = transform

	def __len__(self) -> int:
		return len(self.samples)

	def __getitem__(self, idx):
		path, label = self.samples[idx]
		img = Image.open(path).convert("RGB")
		if self.transform is not None:
			img = self.transform(img)
		return img, label


def build_transforms(image_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
	train_tf = transforms.Compose([
		transforms.Resize((image_size, image_size)),
		transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
		transforms.RandomHorizontalFlip(),
		transforms.RandomVerticalFlip(),
		transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
		transforms.RandomAutocontrast(p=0.3),
		transforms.RandomAdjustSharpness(sharpness_factor=1.5, p=0.3),
		transforms.ToTensor(),
		transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
	])
	val_tf = transforms.Compose([
		transforms.Resize((image_size, image_size)),
		transforms.ToTensor(),
		transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
	])
	return train_tf, val_tf


def _has_valid_images(dir_path: str) -> bool:
	for root, _, files in os.walk(dir_path):
		for f in files:
			ext = os.path.splitext(f)[1].lower()
			if ext in VALID_EXTS:
				return True
	return False


def _gather_samples(data_dir: str) -> Tuple[Dict[str, List[str]], Dict[str, int]]:
	class_names = []
	for name in sorted(os.listdir(data_dir)):
		candidate = os.path.join(data_dir, name)
		if not os.path.isdir(candidate):
			continue
		if name not in VALID_CLASS_DIRS:
			continue
		if _has_valid_images(candidate):
			class_names.append(name)

	if not class_names:
		raise FileNotFoundError(
			f"No valid class folders found under '{data_dir}'. Expected any of: {sorted(VALID_CLASS_DIRS)}"
		)

	class_to_idx = {name: i for i, name in enumerate(class_names)}

	paths_by_class: Dict[str, List[str]] = {name: [] for name in class_names}
	for name in class_names:
		class_dir = os.path.join(data_dir, name)
		for root, _, files in os.walk(class_dir):
			for f in files:
				ext = os.path.splitext(f)[1].lower()
				if ext not in VALID_EXTS:
					continue
				paths_by_class[name].append(os.path.join(root, f))

	return paths_by_class, class_to_idx


def build_datasets(data_dir: str, image_size: int = 224, val_ratio: float = 0.2, seed: int = 42):
	train_tf, val_tf = build_transforms(image_size)
	paths_by_class, class_to_idx = _gather_samples(data_dir)

	# Stratified split per class
	rng = torch.Generator().manual_seed(seed)
	train_samples: List[Tuple[str, int]] = []
	val_samples: List[Tuple[str, int]] = []
	for cls_name, paths in paths_by_class.items():
		if not paths:
			continue
		perm = torch.randperm(len(paths), generator=rng).tolist()
		shuffled = [paths[i] for i in perm]
		val_len = max(1, int(len(shuffled) * val_ratio))
		train_len = max(1, len(shuffled) - val_len)
		val_paths = shuffled[:val_len]
		train_paths = shuffled[val_len:val_len + train_len]
		label = class_to_idx[cls_name]
		train_samples.extend([(p, label) for p in train_paths])
		val_samples.extend([(p, label) for p in val_paths])

	if not train_samples or not val_samples:
		raise RuntimeError("Failed to create stratified train/val splits. Check dataset availability.")

	train_set = LeafImageDataset(samples=train_samples, transform=train_tf)
	val_set = LeafImageDataset(samples=val_samples, transform=val_tf)
	return train_set, val_set, class_to_idx
