import os
import copy
import time
import csv
import random
from pathlib import Path

import torch
import timm
import numpy as np

from torch import nn, optim
from torch.utils.data import DataLoader, ConcatDataset, Subset
from torchvision import datasets, transforms
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


# =========================
# CONFIG — ADJUST THESE
# =========================
PROJECT_DIR = Path(__file__).resolve().parent
ORIGINAL_DATA_DIR = Path(r"D:\Dataset_Preprocessed\Images")
GENERALIZATION_DATA_DIR = Path(r"D:\dataset_generalization_processed")
MODEL_LOAD_PATH = PROJECT_DIR / "models" / "best_model.pth"
MODEL_SAVE_PATH = PROJECT_DIR / "models" / "best_model_generalized.pth"
RESULTS_DIR = PROJECT_DIR / "results"

IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 8
LR = 1e-5
PATIENCE = 3
SEED = 42

# How many images to sample from the ORIGINAL dataset for mixing
ORIGINAL_SAMPLE_PER_CLASS = 500
ORIGINAL_VAL_SAMPLE_PER_CLASS = 500
ORIGINAL_TEST_SAMPLE_PER_CLASS = 500

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# =========================
# TRANSFORMS
# =========================
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(IMAGE_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.15,
        hue=0.05,
    ),
    transforms.RandomRotation(8),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

val_test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# =========================
# DATASET HELPERS
# =========================
def normalize_dataset_labels(dataset, positive_class_name="real"):
    class_lookup = {name.lower(): index for name, index in dataset.class_to_idx.items()}
    normalized_positive_name = positive_class_name.lower()

    if normalized_positive_name not in class_lookup:
        available = ", ".join(dataset.class_to_idx.keys())
        raise ValueError(
            f"Positive class '{positive_class_name}' not found. Available classes: {available}"
        )

    positive_original_idx = class_lookup[normalized_positive_name]
    samples = []
    targets = []
    for path, target in dataset.samples:
        new_target = 1 if target == positive_original_idx else 0
        samples.append((path, new_target))
        targets.append(new_target)

    dataset.samples = samples
    dataset.targets = targets
    dataset.imgs = samples
    return dataset


def sample_subset(dataset, samples_per_class, seed=42):
    """
    Randomly sample a fixed number of images per class from a dataset.
    This prevents the large original dataset from drowning out the small new one.
    """
    class_indices = {}
    for idx, (_, label) in enumerate(dataset.samples):
        if label not in class_indices:
            class_indices[label] = []
        class_indices[label].append(idx)

    rng = random.Random(seed)
    selected = []
    for label, indices in class_indices.items():
        k = min(samples_per_class, len(indices))
        selected.extend(rng.sample(indices, k))

    selected.sort()
    return Subset(dataset, selected)


def get_case_insensitive_mapping(class_to_idx):
    return {name.lower(): idx for name, idx in class_to_idx.items()}


print("\nLoading datasets...")

# Original large dataset
original_train_full = datasets.ImageFolder(
    ORIGINAL_DATA_DIR / "Train",
    transform=train_transform,
)
original_train_mapping = dict(original_train_full.class_to_idx)
original_train_full = normalize_dataset_labels(original_train_full)
original_train_sampled = sample_subset(
    original_train_full,
    ORIGINAL_SAMPLE_PER_CLASS,
    seed=SEED,
)
print(f"Original dataset sampled: {len(original_train_sampled)} images")
print(f"Original class mapping: {original_train_mapping}")

# New generalization dataset
gen_train = datasets.ImageFolder(
    GENERALIZATION_DATA_DIR / "Train",
    transform=train_transform,
)
gen_val = datasets.ImageFolder(
    GENERALIZATION_DATA_DIR / "Validation",
    transform=val_test_transform,
)
gen_test = datasets.ImageFolder(
    GENERALIZATION_DATA_DIR / "Test",
    transform=val_test_transform,
)

gen_train_mapping = dict(gen_train.class_to_idx)
gen_val = normalize_dataset_labels(gen_val)
gen_test = normalize_dataset_labels(gen_test)
gen_train = normalize_dataset_labels(gen_train)

print(f"Generalization train: {len(gen_train)} images")
print(f"Generalization val: {len(gen_val)} images")
print(f"Generalization test: {len(gen_test)} images")
print(f"Generalization class mapping: {gen_train_mapping}")

original_mapping_normalized = get_case_insensitive_mapping(original_train_mapping)
generalization_mapping_normalized = get_case_insensitive_mapping(gen_train_mapping)

assert original_mapping_normalized == generalization_mapping_normalized, (
    f"Label mismatch! Original: {original_train_mapping} "
    f"vs Generalization: {gen_train_mapping}. "
    f"Make sure your folders still represent the same classes."
)
print("\nLabel mapping verified — both datasets match logically.")

original_val_full = datasets.ImageFolder(
    ORIGINAL_DATA_DIR / "Validation",
    transform=val_test_transform,
)
original_val_full = normalize_dataset_labels(original_val_full)
original_val_sampled = sample_subset(original_val_full, ORIGINAL_VAL_SAMPLE_PER_CLASS, seed=SEED)

# Mix training data: sampled original + all generalization
mixed_train = ConcatDataset([original_train_sampled, gen_train])

# Mix validation: sampled original val + all generalization val
mixed_val = ConcatDataset([original_val_sampled, gen_val])

print(f"\nMixed training set size: {len(mixed_train)}")
print(f"Mixed validation set size: {len(mixed_val)}")

pin_memory = torch.cuda.is_available()

train_loader = DataLoader(
    mixed_train,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=pin_memory,
)
val_loader = DataLoader(
    mixed_val,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=pin_memory,
)

gen_test_loader = DataLoader(
    gen_test,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=pin_memory,
)

original_test = datasets.ImageFolder(
    ORIGINAL_DATA_DIR / "Test",
    transform=val_test_transform,
)
original_test = normalize_dataset_labels(original_test)
original_test_sampled = sample_subset(original_test, ORIGINAL_TEST_SAMPLE_PER_CLASS, seed=SEED)
original_test_loader = DataLoader(
    original_test_sampled,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=pin_memory,
)


# =========================
# MODEL
# =========================
print("\nLoading model...")
if not MODEL_LOAD_PATH.exists():
    raise FileNotFoundError(f"Checkpoint not found: {MODEL_LOAD_PATH}")

model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1)
model.load_state_dict(torch.load(MODEL_LOAD_PATH, map_location=device))
model = model.to(device)

criterion = nn.BCEWithLogitsLoss()


def unfreeze_for_generalization(model):
    for param in model.parameters():
        param.requires_grad = False

    for param in model.classifier.parameters():
        param.requires_grad = True

    for param in model.blocks[-1].parameters():
        param.requires_grad = True

    for param in model.blocks[-2].parameters():
        param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable:,} / {total:,} ({100 * trainable / total:.1f}%)")


unfreeze_for_generalization(model)

optimizer = optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LR,
    weight_decay=1e-4,
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2,
)


# =========================
# TRAINING HELPERS
# =========================
def run_epoch(model, loader, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    running_loss = 0.0
    all_labels = []
    all_preds = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.float().unsqueeze(1).to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_train):
            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train:
                loss.backward()
                optimizer.step()

        real_probs = torch.sigmoid(outputs)
        preds = (real_probs >= 0.5).float()

        running_loss += loss.item() * images.size(0)
        all_labels.extend(labels.cpu().numpy().flatten())
        all_preds.extend(preds.cpu().numpy().flatten())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    epoch_f1 = f1_score(all_labels, all_preds, zero_division=0)

    return epoch_loss, epoch_acc, epoch_f1


def evaluate(model, loader, label=""):
    model.eval()
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            real_probs = torch.sigmoid(outputs).cpu().numpy().flatten()
            preds = (real_probs >= 0.5).astype(int)

            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, zero_division=0)
    rec = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, zero_division=0)

    if label:
        print(f"\n===== {label} =====")
        print(f"Accuracy : {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall   : {rec:.4f}")
        print(f"F1-score : {f1:.4f}")
        print("Confusion Matrix:\n", cm)

    return acc, prec, rec, f1, cm, report


# =========================
# TRAINING LOOP
# =========================
print("\nStarting generalization fine-tuning...")
print(f"Epochs: {EPOCHS} | LR: {LR} | Batch: {BATCH_SIZE}")
print(f"Mixed train size: {len(mixed_train)} | Mixed val size: {len(mixed_val)}\n")

best_val_loss = float("inf")
best_weights = copy.deepcopy(model.state_dict())
patience_counter = 0
history = []

for epoch in range(EPOCHS):
    start = time.time()

    train_loss, train_acc, train_f1 = run_epoch(model, train_loader, optimizer)
    val_loss, val_acc, val_f1 = run_epoch(model, val_loader, optimizer=None)

    scheduler.step(val_loss)

    elapsed = time.time() - start

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} F1: {train_f1:.4f} | "
        f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f} | "
        f"Time: {elapsed / 60:.2f} min"
    )

    history.append([
        epoch + 1,
        train_loss,
        train_acc,
        train_f1,
        val_loss,
        val_acc,
        val_f1,
    ])

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_weights = copy.deepcopy(model.state_dict())
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        patience_counter = 0
        print(f"  Best model saved to {MODEL_SAVE_PATH}")
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print("Early stopping triggered.")
            break

model.load_state_dict(best_weights)

csv_path = RESULTS_DIR / "generalization_finetune_log.csv"
with csv_path.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "epoch",
        "train_loss",
        "train_acc",
        "train_f1",
        "val_loss",
        "val_acc",
        "val_f1",
    ])
    writer.writerows(history)
print(f"\nTraining log saved to {csv_path}")


# =========================
# FINAL EVALUATION
# =========================
print("\n" + "=" * 50)
print("FINAL EVALUATION")
print("=" * 50)

gen_acc, gen_prec, gen_rec, gen_f1, gen_cm, gen_report = evaluate(
    model, gen_test_loader, "GENERALIZATION TEST SET"
)

orig_acc, orig_prec, orig_rec, orig_f1, orig_cm, orig_report = evaluate(
    model, original_test_loader, "ORIGINAL TEST SET (sample)"
)

report_path = RESULTS_DIR / "generalization_test_results.txt"
with report_path.open("w") as f:
    f.write("GENERALIZATION TEST SET\n")
    f.write(f"Accuracy : {gen_acc:.4f}\n")
    f.write(f"Precision: {gen_prec:.4f}\n")
    f.write(f"Recall   : {gen_rec:.4f}\n")
    f.write(f"F1-score : {gen_f1:.4f}\n")
    f.write(f"Confusion Matrix:\n{gen_cm}\n\n")
    f.write(gen_report)
    f.write("\n\nORIGINAL TEST SET (sample)\n")
    f.write(f"Accuracy : {orig_acc:.4f}\n")
    f.write(f"Precision: {orig_prec:.4f}\n")
    f.write(f"Recall   : {orig_rec:.4f}\n")
    f.write(f"F1-score : {orig_f1:.4f}\n")
    f.write(f"Confusion Matrix:\n{orig_cm}\n\n")
    f.write(orig_report)

print(f"\nResults saved to {report_path}")
print(f"\nFinal model saved at: {MODEL_SAVE_PATH}")
print("\nDone.")
