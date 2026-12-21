# Ai4Mars — Mars Rover Terrain Segmentation

Semantic segmentation of Mars rover imagery (AI4Mars dataset) to support
obstacle-aware navigation: every pixel is classified as **soil, bedrock,
sand, or big rock**, and the web app turns that mask into a simple
path-hazard readout.

## Layout

```
training/   Kaggle training code (DeepLabV3-ResNet50, PyTorch) + ONNX export
model/      Exported model files and label definitions (added after training)
web/        Static web app: 360° panorama viewer + in-browser segmentation
docs/       Project plan and notes
```

## Workflow

1. **Train on Kaggle** (GPU): run `training/train.py` in a Kaggle notebook
   with the AI4Mars dataset attached. See `training/README.md`.
2. **Export**: the script saves the best checkpoint and exports
   `model.onnx` for the browser (ONNX Runtime Web) — no server needed.
3. **Deploy**: this repo is connected to a static host (Vercel / GitHub
   Pages). Every commit to `main` redeploys the site automatically.

## Status

Fresh restart (Dec 2026). Training code fixed from the earlier notebook
(which crashed in epoch 1 — see `docs/PLAN.md`); first trained model and
real metrics to be added after the Kaggle run. No results are claimed yet.
