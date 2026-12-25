"""
CSC 407 - AI Essentials | Group 9
=================================
Topic:    Machine Learning for Crop Yield Prediction and Agricultural Planning
Dataset:  PlantVillage (https://github.com/spMohanty/PlantVillage-Dataset)
Models:   Custom CNN (baseline), MobileNetV3, ResNet50
Metrics:  Accuracy, Macro-F1, Precision, Recall, Confusion Matrix, ROC-AUC

Group members
-------------
Jabab Moses Moja
Iddrisu Suguru Saibu
Saliu Samed
Angel Gabriel
Abubakari Osman

How the project links to yield prediction and planning
------------------------------------------------------
PlantVillage holds leaf images labelled by crop and disease, not harvest
figures. Plant disease is one of the biggest causes of yield loss, so the
script classifies leaves as healthy or a named disease, then rolls the
predictions up into a per-crop health report (share of healthy vs diseased
leaves, most common disease). A farmer or extension officer can use that
report to estimate yield risk and plan where to spray, replant or inspect.

What the script does
--------------------
 1. Downloads PlantVillage (colour images, 38 classes, ~54k images).
 2. Splits it about 70 / 15 / 15 into train / validation / test, balanced by
    class. All photos of the same leaf stay in one split (no data leakage).
 3. Trains three models:
      - Custom CNN built from scratch (baseline)
      - MobileNetV3-Large, pretrained on ImageNet (transfer learning)
      - ResNet50, pretrained on ImageNet (transfer learning)
 4. Evaluates every model on the same test set: accuracy, macro-F1,
    macro precision, macro recall, confusion matrix, per-class report.
 5. Draws ROC curves: a separate chart for each model on each of the training,
    validation and test sets (nine charts).
 6. Compares the models (metrics, size, speed) in a table and charts.
 7. Produces the crop health report used for agricultural planning.

Running it
----------
  pip install -r requirements.txt
  python group9_plantvillage.py                      # full run (GPU advised)
  python group9_plantvillage.py --subset 0.2 --epochs 3   # quick test run
  python group9_plantvillage.py --models resnet50     # one model only
  python group9_plantvillage.py --roc-only            # ROC charts from saved models
  python group9_plantvillage.py --predict leaf.jpg --models mobilenetv3

On Google Colab: Runtime > Change runtime type > GPU, upload this file and
requirements.txt, then run the same commands with "!" in front.

Everything is written to the ./outputs folder.
"""

import argparse
import json
import os
import random
import subprocess
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures to files; no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DATASET_REPO = "https://github.com/spMohanty/PlantVillage-Dataset.git"
ALL_MODELS = ["custom_cnn", "mobilenetv3", "resnet50"]
MODEL_LABELS = {
    "custom_cnn": "Custom CNN",
    "mobilenetv3": "MobileNetV3",
    "resnet50": "ResNet50",
}


# ----------------------------------------------------------------------------
# 1. Settings
# ----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="CSC 407 Group 9 - PlantVillage model comparison")
    p.add_argument("--data-dir", default="data/PlantVillage-Dataset",
                   help="where the PlantVillage repo is (or will be) cloned")
    p.add_argument("--image-folder", default=None,
                   help="use an existing folder of class sub-folders instead of downloading")
    p.add_argument("--leaf-map", default=None,
                   help="path to leaf-map.json (found automatically in a PlantVillage copy)")
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--warmup-epochs", type=int, default=2,
                   help="epochs with the pretrained backbone frozen (transfer models only)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=3, help="early-stopping patience (epochs)")
    p.add_argument("--subset", type=float, default=1.0,
                   help="fraction of the data to use, e.g. 0.2 for a quick run")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--roc-only", action="store_true",
                   help="skip training: draw the ROC-AUC charts from the saved models")
    p.add_argument("--predict", default=None,
                   help="path to one leaf image: classify it with saved models and exit")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ----------------------------------------------------------------------------
# 2. Data: download, split, load
# ----------------------------------------------------------------------------
def get_image_root(args):
    """Return the folder holding one sub-folder per class."""
    if args.image_folder:
        root = Path(args.image_folder)
        if not root.is_dir():
            raise FileNotFoundError(f"--image-folder not found: {root}")
        return root

    repo = Path(args.data_dir)
    root = repo / "raw" / "color"
    if not root.is_dir():
        print(f"Downloading PlantVillage into {repo} (about 2 GB, this takes a while)...")
        repo.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", DATASET_REPO, str(repo)], check=True)
    if not root.is_dir():
        raise FileNotFoundError(f"Expected class folders in {root}")
    return root


def find_leaf_map(root, args):
    """leaf-map.json comes with PlantVillage and says which photos show the same leaf."""
    path = Path(args.leaf_map) if args.leaf_map else Path(root).resolve().parents[1] / "leaf-map.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. It is needed to keep all photos of a leaf in one split. "
            "Download leaf-map.json from https://github.com/spMohanty/PlantVillage-Dataset "
            "and pass --leaf-map <path>.")
    return json.loads(path.read_text(encoding="utf-8"))


def leaf_id(path, class_name, leaf_map):
    """Name of the leaf in a photo (same lookup as the dataset's own plant_village.py)."""
    ident = Path(path).name.replace("_final_masked", "").split("___")[-1].split("copy")[0]
    for ext in (".jpg", ".JPG", ".png", ".PNG"):
        ident = ident.replace(ext, "")
    ident = ident.strip()
    matches = leaf_map.get(ident.lower(), [])
    if len(matches) == 1:
        return matches[0]
    for match in matches:
        if class_name in match:
            return match
    return f"{class_name}:::{ident}"  # not in the map: treat the photo as its own leaf


def split_dataset(root, subset, seed, leaf_map, out_dir=None):
    """About 70 / 15 / 15, balanced by class, with all photos of a leaf in the same split.

    PlantVillage has several photos of many leaves. If photos of one leaf were in both the
    training and the test set, the model could recognise the leaf and score too high.
    """
    folder = datasets.ImageFolder(str(root))
    paths = [p for p, _ in folder.samples]
    labels = [y for _, y in folder.samples]

    if subset < 1.0:
        paths, _, labels, _ = train_test_split(
            paths, labels, train_size=subset, stratify=labels, random_state=seed)

    leaves = [leaf_id(p, folder.classes[y], leaf_map) for p, y in zip(paths, labels)]
    # 20 equal parts (5% each): 3 for test, 3 for validation, 14 for training.
    parts = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    split_of = ["train"] * len(paths)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class")
        for k, (_, held_out) in enumerate(parts.split(paths, labels, groups=leaves)):
            if k == 6:
                break
            for i in held_out:
                split_of[i] = "test" if k < 3 else "val"

    table = pd.DataFrame({"split": split_of, "class": [folder.classes[y] for y in labels],
                          "leaf": leaves, "file": [Path(p).name for p in paths]})
    if table.groupby("leaf")["split"].nunique().max() > 1:
        raise RuntimeError("Data leakage: a leaf appears in more than one split")
    print(f"Split by leaf: {table['leaf'].nunique()} leaves, none shared between splits")
    if out_dir is not None:
        table.to_csv(Path(out_dir) / "data_split.csv", index=False)

    splits = {name: [(p, y) for p, y, s in zip(paths, labels, split_of) if s == name]
              for name in ("train", "val", "test")}
    return splits, folder.classes


class LeafDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        image = Image.open(path).convert("RGB")
        return self.transform(image), label


def build_transforms(img_size):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


def build_loaders(splits, args, device):
    train_tf, eval_tf = build_transforms(args.img_size)
    pin = device.type == "cuda"
    loaders = {}
    for name, samples in splits.items():
        ds = LeafDataset(samples, train_tf if name == "train" else eval_tf)
        loaders[name] = DataLoader(ds, batch_size=args.batch_size, shuffle=(name == "train"),
                                   num_workers=args.workers, pin_memory=pin)
    return loaders


def plot_class_distribution(splits, class_names, out_dir):
    counts = Counter(y for _, y in splits["train"])
    names = [pretty_class(class_names[i]) for i in range(len(class_names))]
    values = [counts.get(i, 0) for i in range(len(class_names))]
    plt.figure(figsize=(12, 9))
    sns.barplot(x=values, y=names, color="#3a7d44")
    plt.title("Training images per class (PlantVillage)")
    plt.xlabel("Images")
    plt.tight_layout()
    plt.savefig(out_dir / "class_distribution.png", dpi=150)
    plt.close()


# ----------------------------------------------------------------------------
# 3. Models
# ----------------------------------------------------------------------------
class CustomCNN(nn.Module):
    """Baseline CNN trained from scratch: 5 conv blocks + global pooling."""

    def __init__(self, num_classes):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            block(3, 32), block(32, 64), block(64, 128), block(128, 256), block(256, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_model(name, num_classes, pretrained=True):
    """Returns (model, list of head parameters) for the given model name."""
    if name == "custom_cnn":
        model = CustomCNN(num_classes)
        return model, list(model.parameters())

    if name == "mobilenetv3":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        in_f = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_f, num_classes)
        return model, list(model.classifier.parameters())

    if name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, num_classes))
        return model, list(model.fc.parameters())

    raise ValueError(f"Unknown model: {name}")


def set_backbone_trainable(model, head_params, trainable):
    head_ids = {id(p) for p in head_params}
    for p in model.parameters():
        if id(p) not in head_ids:
            p.requires_grad = trainable


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------------
# 4. Training
# ----------------------------------------------------------------------------
def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    """One pass over the loader. Trains if an optimizer is given."""
    training = optimizer is not None
    model.train(training)
    use_amp = device.type == "cuda"
    total_loss, y_true, y_pred = 0.0, [], []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        total_loss += loss.item() * images.size(0)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(outputs.argmax(1).cpu().tolist())

    n = len(loader.dataset)
    return (total_loss / n,
            accuracy_score(y_true, y_pred),
            f1_score(y_true, y_pred, average="macro", zero_division=0))


def make_optimizer(model, lr):
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)


def train_model(name, loaders, num_classes, args, device, out_dir):
    print(f"\n{'=' * 70}\nTraining {MODEL_LABELS[name]}\n{'=' * 70}")
    model, head_params = build_model(name, num_classes)
    model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    is_transfer = name != "custom_cnn"

    # Transfer models: train only the new head first, then fine-tune everything
    # with a smaller learning rate. The custom CNN trains fully from the start.
    if is_transfer and args.warmup_epochs > 0:
        set_backbone_trainable(model, head_params, False)
        lr = args.lr
    else:
        lr = args.lr if not is_transfer else args.lr / 10
    optimizer = make_optimizer(model, lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max",
                                                           factor=0.5, patience=1)

    history = defaultdict(list)
    best_f1, bad_epochs = -1.0, 0
    ckpt = out_dir / f"{name}_best.pt"
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        if is_transfer and epoch == args.warmup_epochs + 1 and args.warmup_epochs > 0:
            print("  -> unfreezing backbone for fine-tuning")
            set_backbone_trainable(model, head_params, True)
            optimizer = make_optimizer(model, args.lr / 10)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max",
                                                                   factor=0.5, patience=1)
            bad_epochs = 0

        tr_loss, tr_acc, tr_f1 = run_epoch(model, loaders["train"], criterion, device,
                                           optimizer, scaler)
        va_loss, va_acc, va_f1 = run_epoch(model, loaders["val"], criterion, device)
        scheduler.step(va_f1)

        for k, v in [("train_loss", tr_loss), ("train_acc", tr_acc), ("train_f1", tr_f1),
                     ("val_loss", va_loss), ("val_acc", va_acc), ("val_f1", va_f1)]:
            history[k].append(v)
        print(f"  epoch {epoch:>2}/{args.epochs} | train loss {tr_loss:.4f} acc {tr_acc:.4f} "
              f"| val loss {va_loss:.4f} acc {va_acc:.4f} macro-F1 {va_f1:.4f}")

        if va_f1 > best_f1:
            best_f1, bad_epochs = va_f1, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad_epochs += 1
            in_warmup = is_transfer and epoch <= args.warmup_epochs
            if bad_epochs >= args.patience and not in_warmup:
                print(f"  early stopping: no val macro-F1 gain for {args.patience} epochs")
                break

    train_time = time.time() - start
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    plot_history(history, name, out_dir)
    print(f"  best val macro-F1 {best_f1:.4f} | training time {train_time / 60:.1f} min")
    return model, dict(history), train_time


def plot_history(history, name, out_dir):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key, title in zip(axes, ["loss", "acc", "f1"], ["Loss", "Accuracy", "Macro-F1"]):
        ax.plot(epochs, history[f"train_{key}"], "o-", label="train")
        ax.plot(epochs, history[f"val_{key}"], "o-", label="validation")
        ax.set_title(f"{MODEL_LABELS[name]} - {title}")
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / f"{name}_training_curves.png", dpi=150)
    plt.close()


# ----------------------------------------------------------------------------
# 5. Evaluation
# ----------------------------------------------------------------------------
@torch.no_grad()
def predict_loader(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    for images, labels in loader:
        outputs = model(images.to(device))
        y_true.extend(labels.tolist())
        y_pred.extend(outputs.argmax(1).cpu().tolist())
    return np.array(y_true), np.array(y_pred)


@torch.no_grad()
def time_inference(model, device, img_size, runs=30):
    """Average milliseconds to classify one image (batch size 1)."""
    model.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(5):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(runs):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / runs * 1000


def evaluate_model(name, model, loader, class_names, device, args, out_dir):
    y_true, y_pred = predict_loader(model, loader, device)
    labels = list(range(len(class_names)))

    metrics = {
        "Model": MODEL_LABELS[name],
        "Accuracy": accuracy_score(y_true, y_pred),
        "Macro-F1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "Precision (macro)": precision_score(y_true, y_pred, labels=labels, average="macro",
                                             zero_division=0),
        "Recall (macro)": recall_score(y_true, y_pred, labels=labels, average="macro",
                                       zero_division=0),
        "Parameters (M)": count_params(model) / 1e6,
        "Size (MB)": os.path.getsize(out_dir / f"{name}_best.pt") / 1e6,
        "Inference (ms/image)": time_inference(model, device, args.img_size),
    }

    report = classification_report(y_true, y_pred, labels=labels,
                                   target_names=[pretty_class(c) for c in class_names],
                                   digits=4, zero_division=0)
    (out_dir / f"{name}_classification_report.txt").write_text(report)

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    np.savetxt(out_dir / f"{name}_confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    plot_confusion_matrix(cm, class_names, name, out_dir)

    print(f"\n{MODEL_LABELS[name]} - test results")
    for k in ["Accuracy", "Macro-F1", "Precision (macro)", "Recall (macro)"]:
        print(f"  {k:<18} {metrics[k]:.4f}")
    return metrics, y_true, y_pred


def plot_confusion_matrix(cm, class_names, name, out_dir):
    with np.errstate(divide="ignore", invalid="ignore"):
        cm_norm = np.nan_to_num(cm.astype(float) / cm.sum(axis=1, keepdims=True))
    names = [pretty_class(c) for c in class_names]
    plt.figure(figsize=(18, 15))
    sns.heatmap(cm_norm, cmap="Greens", xticklabels=names, yticklabels=names,
                vmin=0, vmax=1, cbar_kws={"label": "Share of true class"})
    plt.title(f"{MODEL_LABELS[name]} - normalised confusion matrix (test set)")
    plt.xlabel("Predicted class")
    plt.ylabel("True class")
    plt.xticks(fontsize=7, rotation=90)
    plt.yticks(fontsize=7)
    plt.tight_layout()
    plt.savefig(out_dir / f"{name}_confusion_matrix.png", dpi=150)
    plt.close()


def compare_models(results, out_dir):
    df = pd.DataFrame(results).set_index("Model")
    df.round(4).to_csv(out_dir / "model_comparison.csv")
    print(f"\n{'=' * 70}\nModel comparison (test set)\n{'=' * 70}")
    print(df.round(4).to_string())

    score_cols = ["Accuracy", "Macro-F1", "Precision (macro)", "Recall (macro)"]
    ax = df[score_cols].plot(kind="bar", figsize=(10, 5), rot=0,
                             color=["#1b4332", "#40916c", "#74c69d", "#b7e4c7"])
    low = max(0.0, df[score_cols].values.min() - 0.05)
    ax.set_ylim(low, 1.0)
    ax.set_title("Test-set metrics by model")
    ax.set_ylabel("Score")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_dir / "model_comparison_metrics.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    df["Parameters (M)"].plot(kind="bar", ax=axes[0], rot=0, color="#40916c",
                              title="Model size (millions of parameters)")
    df["Inference (ms/image)"].plot(kind="bar", ax=axes[1], rot=0, color="#95d5b2",
                                    title="Inference time per image (ms)")
    plt.tight_layout()
    plt.savefig(out_dir / "model_comparison_efficiency.png", dpi=150)
    plt.close()

    best = df["Macro-F1"].idxmax()
    fastest = df["Inference (ms/image)"].idxmin()
    print(f"\nBest macro-F1: {best} ({df.loc[best, 'Macro-F1']:.4f})")
    print(f"Fastest model: {fastest} ({df.loc[fastest, 'Inference (ms/image)']:.1f} ms/image)")
    return df


# ----------------------------------------------------------------------------
# 6. Agricultural planning: crop health report
# ----------------------------------------------------------------------------
def pretty_class(raw):
    """'Tomato___Late_blight' -> 'Tomato - Late blight'."""
    crop, _, disease = raw.partition("___")
    crop = crop.replace("_", " ").replace(",", "").strip()
    disease = disease.replace("_", " ").strip()
    return f"{crop} - {disease}" if disease else crop


def split_class(raw):
    crop, _, disease = raw.partition("___")
    return crop.replace("_", " ").replace(",", "").strip(), disease.replace("_", " ").strip()


def crop_health_report(y_pred, class_names, model_label, out_dir):
    """Groups predictions by crop to show how much of each crop looks diseased.

    In the field, the share of diseased leaves is an early warning of yield
    loss, which tells a planner where to act first.
    """
    per_crop = defaultdict(Counter)
    for p in y_pred:
        crop, disease = split_class(class_names[p])
        per_crop[crop][disease] += 1

    rows = []
    for crop, counts in sorted(per_crop.items()):
        total = sum(counts.values())
        healthy = counts.get("healthy", 0)
        diseases = {d: n for d, n in counts.items() if d != "healthy"}
        top = max(diseases, key=diseases.get) if diseases else "-"
        share = 100 * (total - healthy) / total
        if share >= 50:
            action = "High yield risk: treat and inspect now"
        elif share >= 20:
            action = "Moderate risk: targeted treatment, monitor weekly"
        else:
            action = "Low risk: routine monitoring"
        rows.append({
            "Crop": crop,
            "Leaves checked": total,
            "Healthy (%)": round(100 * healthy / total, 1),
            "Diseased (%)": round(share, 1),
            "Most common disease": top,
            "Suggested action": action,
        })

    df = pd.DataFrame(rows).sort_values("Diseased (%)", ascending=False)
    df.to_csv(out_dir / "crop_health_report.csv", index=False)
    print(f"\nCrop health report (predictions from {model_label})")
    print(df.to_string(index=False))

    plt.figure(figsize=(10, 5))
    sns.barplot(data=df, x="Diseased (%)", y="Crop", color="#bc4749")
    plt.title(f"Share of leaves predicted diseased, by crop ({model_label})")
    plt.xlim(0, 100)
    plt.tight_layout()
    plt.savefig(out_dir / "crop_health_report.png", dpi=150)
    plt.close()
    return df


# ----------------------------------------------------------------------------
# 7. ROC-AUC curves: one chart per model per data split
# ----------------------------------------------------------------------------
SPLIT_LABELS = {"train": "training", "val": "validation", "test": "test"}


@torch.no_grad()
def collect_probabilities(nets, samples, args, device):
    """Class probabilities from every model for the same images, in one pass.

    Images are only resized and normalised here (no random augmentation), so
    the training, validation and test curves are directly comparable.
    """
    _, eval_tf = build_transforms(args.img_size)
    loader = DataLoader(LeafDataset(samples, eval_tf), batch_size=64, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == "cuda")
    probs, y_true = {name: [] for name in nets}, []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        for name, net in nets.items():
            probs[name].append(torch.softmax(net(images), dim=1).cpu().numpy())
        y_true.extend(labels.tolist())
    return {k: np.concatenate(v) for k, v in probs.items()}, np.array(y_true)


def plot_roc(y_true, probs, name, split, out_dir):
    """One-vs-rest ROC curves for one model on one split. Returns AUC values."""
    grid = np.linspace(0, 1, 2001)
    onehot = np.eye(probs.shape[1], dtype=int)[y_true]
    curves, class_auc = [], []
    for c in range(probs.shape[1]):
        if onehot[:, c].min() == onehot[:, c].max():
            continue  # class missing from a small subset: no curve possible
        fpr, tpr, _ = roc_curve(onehot[:, c], probs[:, c])
        curves.append((fpr, tpr))
        class_auc.append(auc(fpr, tpr))
    macro_tpr = np.mean([np.interp(grid, f, t) for f, t in curves], axis=0)
    macro_tpr[0] = 0.0
    macro_auc = float(np.mean(class_auc))
    micro_fpr, micro_tpr, _ = roc_curve(onehot.ravel(), probs.ravel())
    micro_auc = auc(micro_fpr, micro_tpr)

    def draw(ax):
        for f, t in curves:
            ax.plot(f, t, color="#95d5b2", lw=0.8, alpha=0.7)
        ax.plot(grid, macro_tpr, color="#1b4332", lw=2.2)
        ax.plot(micro_fpr, micro_tpr, color="#bc4749", lw=2.2, ls="--")

    fig, ax = plt.subplots(figsize=(7, 6))
    draw(ax)
    ax.plot([0, 1], [0, 1], color="grey", lw=1, ls=":")
    ax.plot([], [], color="#1b4332", lw=2.2, label=f"Macro average (AUC = {macro_auc:.4f})")
    ax.plot([], [], color="#bc4749", lw=2.2, ls="--",
            label=f"Micro average (AUC = {micro_auc:.4f})")
    ax.plot([], [], color="#95d5b2", lw=1.5, label=f"Each class ({len(curves)} curves)")
    ax.plot([], [], color="grey", lw=1, ls=":", label="Random guessing (AUC = 0.5)")
    ax.set(xlim=(-0.01, 1), ylim=(0, 1.01), xlabel="False positive rate",
           ylabel="True positive rate",
           title=f"{MODEL_LABELS[name]} - ROC curve ({SPLIT_LABELS[split]} set)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    zoom = ax.inset_axes([0.42, 0.42, 0.5, 0.36])  # close-up of the top-left corner
    draw(zoom)
    zoom.set(xlim=(0, 0.05), ylim=(0.9, 1.002))
    zoom.set_title("Close-up of top-left corner", fontsize=8)
    zoom.tick_params(labelsize=7)
    zoom.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_roc_{split}.png", dpi=150)
    plt.close(fig)
    return macro_auc, micro_auc, min(class_auc)


def roc_analysis(splits, class_names, device, args, out_dir):
    nets = {}
    for name in args.models:
        ckpt = out_dir / f"{name}_best.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"No saved model at {ckpt}: train it first")
        net, _ = build_model(name, len(class_names), pretrained=False)
        net.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        nets[name] = net.to(device).eval()

    rows = []
    for split, samples in splits.items():
        print(f"ROC-AUC: {SPLIT_LABELS[split]} set ({len(samples)} images)")
        probs, y_true = collect_probabilities(nets, samples, args, device)
        for name in nets:
            macro, micro, worst = plot_roc(y_true, probs[name], name, split, out_dir)
            rows.append({
                "Model": MODEL_LABELS[name],
                "Data split": SPLIT_LABELS[split],
                "Images": len(samples),
                "Macro ROC-AUC": macro,
                "Micro ROC-AUC": micro,
                "Lowest class AUC": worst,
                "Accuracy": accuracy_score(y_true, probs[name].argmax(1)),
            })
    df = pd.DataFrame(rows)
    df["Model"] = pd.Categorical(df["Model"], [MODEL_LABELS[n] for n in nets], ordered=True)
    df = df.sort_values("Model", kind="stable")
    df.round(6).to_csv(out_dir / "roc_auc_summary.csv", index=False)
    print("\nROC-AUC by model and data split")
    print(df.round(6).to_string(index=False))
    return df


# ----------------------------------------------------------------------------
# 8. Single-image prediction
# ----------------------------------------------------------------------------
@torch.no_grad()
def predict_image(image_path, args, device, out_dir):
    meta_path = out_dir / "class_names.json"
    if not meta_path.exists():
        raise FileNotFoundError("Train the models first: class_names.json not found in "
                                f"{out_dir}")
    class_names = json.loads(meta_path.read_text())
    _, eval_tf = build_transforms(args.img_size)
    x = eval_tf(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)

    for name in args.models:
        ckpt = out_dir / f"{name}_best.pt"
        if not ckpt.exists():
            print(f"{MODEL_LABELS[name]}: no saved model, skipped")
            continue
        model, _ = build_model(name, len(class_names), pretrained=False)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        model.to(device).eval()
        probs = torch.softmax(model(x), dim=1)[0].cpu()
        top = torch.topk(probs, k=3)
        print(f"\n{MODEL_LABELS[name]}:")
        for p, i in zip(top.values.tolist(), top.indices.tolist()):
            print(f"  {pretty_class(class_names[i]):<45} {100 * p:5.1f}%")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")

    if args.predict:
        predict_image(args.predict, args, device, out_dir)
        return

    root = get_image_root(args)
    leaf_map = find_leaf_map(root, args)
    splits, class_names = split_dataset(root, args.subset, args.seed, leaf_map, out_dir)
    (out_dir / "class_names.json").write_text(json.dumps(class_names, indent=2))
    print(f"Classes: {len(class_names)} | train {len(splits['train'])} | "
          f"val {len(splits['val'])} | test {len(splits['test'])}")
    if args.roc_only:
        roc_analysis(splits, class_names, device, args, out_dir)
        return
    plot_class_distribution(splits, class_names, out_dir)
    loaders = build_loaders(splits, args, device)

    results, histories, predictions = [], {}, {}
    for name in args.models:
        model, history, train_time = train_model(name, loaders, len(class_names),
                                                 args, device, out_dir)
        metrics, _, y_pred = evaluate_model(name, model, loaders["test"], class_names,
                                            device, args, out_dir)
        metrics["Training time (min)"] = train_time / 60
        metrics["Epoch limit"] = args.epochs
        metrics["Epochs run"] = len(history["train_loss"])
        metrics["Best epoch"] = int(np.argmax(history["val_f1"])) + 1
        results.append(metrics)
        histories[name] = history
        predictions[name] = y_pred
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    (out_dir / "training_history.json").write_text(json.dumps(histories, indent=2))
    comparison = compare_models(results, out_dir)

    best_label = comparison["Macro-F1"].idxmax()
    best_key = next(k for k, v in MODEL_LABELS.items() if v == best_label)
    crop_health_report(predictions[best_key], class_names, best_label, out_dir)
    roc_analysis(splits, class_names, device, args, out_dir)

    print(f"\nAll results saved in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
