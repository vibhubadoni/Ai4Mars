# Training on Kaggle

1. Create a Kaggle notebook, attach the AI4Mars dataset, enable a GPU
   accelerator (T4 is enough; single GPU — do not use DataParallel).
2. Upload `train.py` (or clone this repo in the notebook) and run:

```bash
python train.py --data-dir /kaggle/input/<dataset>/ai4mars-dataset-merged-0.1/msl --epochs 20
```

3. Download `best_model.pth`, `metrics.json`, and `model.onnx` from the
   notebook output. Commit `model.onnx` + `metrics.json` into `model/`
   (the `.pth` stays out of git — see `.gitignore`).

Classes: 0 soil, 1 bedrock, 2 sand, 3 big rock; 255 = ignore.
Input: 512×512 RGB, ImageNet normalisation.
