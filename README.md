## Black Pepper Disease Detection Toolkit

This toolkit provides:
- Disease classification for black pepper leaves
- Severity estimation from images
- Survival rate estimation based on disease and severity
- Pesticide recommendations (parsing a provided PDF report when possible)

### Dataset layout
Place your folders like this (already present):
- `black_pepper_healthy/`
- `black_pepper_leaf_blight/`
- `black_pepper_yellow_mottle_virus/`

### Install
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Train
```bash
python -m src.train --data_dir "." --output "models/resnet18.pt" --epochs 10
```

### Inference on a single image
```bash
python -m src.infer --image path/to/image.jpg --weights models/resnet18.pt
```

### CLI with all features
```bash
python -m src.cli predict --image path/to/image.jpg --weights models/resnet18.pt \
  --report "2022_26_PROJECT_PHASE___I_REPORT_LaTex_TEMPLATE__NEW___1___1___1___1_ (5).pdf"
```

### Notes

### Web app (FastAPI)
```bash
python -m uvicorn src.web.app:app --reload
# open http://127.0.0.1:8000
```

### Batch inference
```bash
python -m src.batch_infer --images_dir dataset/black_pepper_leaf_blight --weights models/resnet18.pt --out results/predictions.csv
```

### Results
- See `results/` for confusion matrix, report and predictions.

### License
MIT

- Training expects the three class folders listed above within the `--data_dir` path.
- Severity is estimated by simple color/texture heuristics; you can improve it with masks/segmentation in the future.
