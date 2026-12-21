"""AI4Mars terrain segmentation — DeepLabV3-ResNet50 (PyTorch).

Run on Kaggle with a GPU and the AI4Mars dataset attached:
    python train.py --data-dir /kaggle/input/<dataset>/ai4mars-dataset-merged-0.1/msl

Outputs: best_model.pth, metrics.json, model.onnx (for the web app).
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
import torchvision.transforms.functional as TF
import torchvision.models.segmentation as segmentation
from torchvision.models.segmentation.deeplabv3 import DeepLabHead

NUM_CLASSES = 4  # 0=soil, 1=bedrock, 2=sand, 3=big rock
IGNORE_INDEX = 255
IMAGE_SIZE = (512, 512)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
CLASS_NAMES = ["soil", "bedrock", "sand", "big rock"]


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_pairs(image_dir, label_dir):
    pairs = []
    for label_file in sorted(os.listdir(label_dir)):
        if not label_file.lower().endswith(".png"):
            continue
        name = os.path.splitext(label_file)[0]
        for ext in (".JPG", ".jpg", ".png"):
            img = os.path.join(image_dir, name + ext)
            if os.path.exists(img):
                pairs.append((img, os.path.join(label_dir, label_file)))
                break
    if not pairs:
        raise ValueError(f"No image/mask pairs under {image_dir} + {label_dir}")
    return pairs


class AI4Mars(Dataset):
    def __init__(self, pairs, augment=False):
        self.pairs = pairs
        self.augment = augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]
        image = Image.open(img_path).convert("RGB").resize(IMAGE_SIZE, Image.BILINEAR)
        mask = Image.open(mask_path).convert("RGB").resize(IMAGE_SIZE, Image.NEAREST)
        if self.augment:
            if random.random() > 0.5:
                image, mask = TF.hflip(image), TF.hflip(mask)
            angle = random.uniform(-15, 15)
            image = TF.rotate(image, angle, fill=0)
            mask = TF.rotate(mask, angle, fill=(255, 255, 255))
            if random.random() > 0.5:
                image = TF.adjust_brightness(image, random.uniform(0.8, 1.2))
                image = TF.adjust_contrast(image, random.uniform(0.8, 1.2))
        image = TF.normalize(TF.to_tensor(image), MEAN, STD)
        mask_idx = np.array(mask)[:, :, 0].copy()  # masks are (c, c, c)
        return image, torch.tensor(mask_idx, dtype=torch.long)


def get_model():
    model = segmentation.deeplabv3_resnet50(weights="DEFAULT")
    model.classifier = DeepLabHead(2048, NUM_CLASSES)
    model.aux_classifier = None
    return model


class DiceLoss(nn.Module):
    def forward(self, logits, targets):
        valid = targets != IGNORE_INDEX
        probs = F.softmax(logits, dim=1)
        one_hot = F.one_hot(targets.clamp(0, NUM_CLASSES - 1), NUM_CLASSES)
        one_hot = one_hot.permute(0, 3, 1, 2).float() * valid.unsqueeze(1)
        probs = probs * valid.unsqueeze(1)
        inter = (probs * one_hot).sum(dim=(0, 2, 3))
        denom = probs.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
        return 1 - ((2 * inter + 1) / (denom + 1)).mean()


def class_weights(pairs, sample=2000):
    counts = np.zeros(NUM_CLASSES, dtype=np.float64)
    for _, mask_path in pairs[:sample]:
        mask = np.array(Image.open(mask_path).convert("RGB"))[:, :, 0]
        for c in range(NUM_CLASSES):
            counts[c] += (mask == c).sum()
    weights = 1.0 / np.sqrt(counts + 1)
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for images, masks in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            preds = model(images.to(device))["out"].argmax(1).cpu().numpy()
        masks = masks.numpy()
        valid = masks != IGNORE_INDEX
        np.add.at(confusion, (masks[valid], preds[valid]), 1)
    ious = []
    for c in range(NUM_CLASSES):
        union = confusion[c].sum() + confusion[:, c].sum() - confusion[c, c]
        ious.append(float(confusion[c, c] / union) if union else 0.0)
    return {
        "pixel_accuracy": float(np.trace(confusion) / confusion.sum()),
        "miou": float(np.mean(ious)),
        "per_class_iou": dict(zip(CLASS_NAMES, ious)),
    }


def export_onnx(model, path, device):
    model.eval()

    class Exporter(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m(x)["out"]

    dummy = torch.randn(1, 3, *IMAGE_SIZE, device=device)
    torch.onnx.export(
        Exporter(model), dummy, path,
        input_names=["input"], output_names=["logits"],
        opset_version=17, do_constant_folding=True,
    )
    print(f"Exported {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True,
                    help=".../ai4mars-dataset-merged-0.1/msl")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()

    seed_everything()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    os.makedirs(args.out_dir, exist_ok=True)

    image_dir = os.path.join(args.data_dir, "images/edr")
    train_pairs = find_pairs(image_dir, os.path.join(args.data_dir, "labels/train"))
    test_pairs = find_pairs(image_dir, os.path.join(args.data_dir, "labels/test"))
    n_val = int(0.2 * len(train_pairs))
    train_set, val_set = random_split(
        train_pairs, [len(train_pairs) - n_val, n_val],
        generator=torch.Generator().manual_seed(42))
    print(f"train {len(train_set)}  val {len(val_set)}  test {len(test_pairs)}")

    # drop_last=True + single GPU: fixes the old BatchNorm crash on the
    # final uneven batch under DataParallel.
    train_loader = DataLoader(AI4Mars(list(train_set), augment=True),
                              batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(AI4Mars(list(val_set)), batch_size=args.batch_size,
                            num_workers=4, pin_memory=True)
    test_loader = DataLoader(AI4Mars(test_pairs), batch_size=args.batch_size,
                             num_workers=4, pin_memory=True)

    model = get_model().to(device)
    weights = class_weights(train_pairs).to(device)
    print("Class weights:", weights.tolist())
    ce = nn.CrossEntropyLoss(weight=weights, ignore_index=IGNORE_INDEX)
    dice = DiceLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=2, factor=0.5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_miou, bad_epochs = 0.0, 0
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type,
                                enabled=device.type == "cuda"):
                logits = model(images)["out"]
                loss = ce(logits, masks) + dice(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item()
        val = evaluate(model, val_loader, device)
        scheduler.step(val["miou"])
        print(f"Epoch {epoch + 1}/{args.epochs}  loss {total / len(train_loader):.4f}"
              f"  val acc {val['pixel_accuracy']:.4f}  val mIoU {val['miou']:.4f}")
        if val["miou"] > best_miou:
            best_miou, bad_epochs = val["miou"], 0
            torch.save(model.state_dict(),
                       os.path.join(args.out_dir, "best_model.pth"))
            print("  -> saved best checkpoint")
        else:
            bad_epochs += 1
            if bad_epochs >= 4:
                print("Early stopping.")
                break

    model.load_state_dict(torch.load(os.path.join(args.out_dir, "best_model.pth"),
                                     map_location=device))
    metrics = {"val_best_miou": best_miou,
               "test": evaluate(model, test_loader, device)}
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    export_onnx(model, os.path.join(args.out_dir, "model.onnx"), device)


if __name__ == "__main__":
    main()
