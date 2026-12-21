# Plan

## Why the old notebook crashed
The earlier Kaggle run (DeepLabV3-ResNet50, batch 8, 2× T4 via
`nn.DataParallel`) died in epoch 1:
`ValueError: Expected more than 1 value per channel when training, got
input size torch.Size([1, 256, 1, 1])` — the last, uneven batch left a
single sample on one GPU, and BatchNorm in the ASPP pooling branch
cannot train on batch size 1. No checkpoint or metrics were produced.

## Fixes in training/train.py
- Single GPU by default (no DataParallel), `drop_last=True` on train loader.
- Loss: CrossEntropy (ignore 255) + Dice, with optional class weights
  computed from the training masks (big rock is rare).
- Metrics from an accumulated confusion matrix: per-class IoU, mIoU,
  pixel accuracy — not a mean of per-batch scores.
- Held-out test split (`labels/test`) evaluated once at the end.
- Best checkpoint by val mIoU; ONNX export (opset 17, fixed 512×512)
  verified against PyTorch output before saving.

## Stages
1. Repo scaffold + hosted empty site (prove the deploy loop).
2. Panorama viewer + capture in `web/`, dummy mask.
3. Kaggle training run; commit `model/model.onnx` + real metrics.
4. In-browser inference (ONNX Runtime Web), hazard score, polish.
