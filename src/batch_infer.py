import os
import argparse
import csv
import glob
from typing import List, Dict

from .infer import predict


def find_images(data_dir: str, classes: List[str]) -> List[str]:
	patterns = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff", "*.webp"]
	paths: List[str] = []
	for cls in classes:
		cls_dir = os.path.join(data_dir, cls)
		if not os.path.isdir(cls_dir):
			continue
		for pat in patterns:
			paths.extend(sorted(glob.glob(os.path.join(cls_dir, pat))))
	return paths


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument('--data_dir', type=str, default='.')
	parser.add_argument('--weights', type=str, required=True)
	parser.add_argument('--report', type=str, default=None)
	parser.add_argument('--out', type=str, default='results/predictions.csv')
	args = parser.parse_args()

	classes = [
		"black_pepper_healthy",
		"black_pepper_leaf_blight",
		"black_pepper_yellow_mottle_virus",
	]
	images = find_images(args.data_dir, classes)
	if not images:
		print(f"No images found under {args.data_dir} in expected class folders: {classes}")
		return

	rows = []
	os.makedirs(os.path.dirname(args.out), exist_ok=True)
	counts: Dict[str, int] = {}
	for p in images:
		res = predict(p, args.weights, image_size=224, report=args.report)
		rows.append({
			'image': p,
			'pred_disease': res['disease'],
			'confidence': res['confidence'],
			'severity': res['severity'],
			'survival_rate': res['survival_rate'],
			'recommendation': res['recommendation'],
		})
		counts[res['disease']] = counts.get(res['disease'], 0) + 1
		print(f"{p}: disease={res['disease']} | conf={res['confidence']:.4f} | severity={res['severity']:.3f} | survival={res['survival_rate']:.3f} | recommendation={res['recommendation']}")

	with open(args.out, 'w', newline='') as f:
		writer = csv.DictWriter(f, fieldnames=['image','pred_disease','confidence','severity','survival_rate','recommendation'])
		writer.writeheader()
		writer.writerows(rows)

	md_path = os.path.join(os.path.dirname(args.out), 'summary.md')
	with open(md_path, 'w') as f:
		f.write("### Prediction Summary\n\n")
		f.write(f"Total images: {len(rows)}\n\n")
		for k in sorted(counts.keys()):
			f.write(f"- {k}: {counts[k]}\n")
		f.write("\nTop 5 predictions by confidence:\n\n")
		top5 = sorted(rows, key=lambda r: r['confidence'], reverse=True)[:5]
		for r in top5:
			f.write(f"- {r['image']}: {r['pred_disease']} (conf={r['confidence']:.4f}, severity={r['severity']:.3f}, survival={r['survival_rate']:.3f})\n")
	print(f"Saved {len(rows)} rows to {args.out} and summary to {md_path}")


if __name__ == '__main__':
	main()
