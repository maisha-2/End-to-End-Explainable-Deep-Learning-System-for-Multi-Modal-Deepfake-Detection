import os
import copy
import time
import csv
import torch
import timm
import numpy as np

from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# CONFIG
DATA_DIR = r"D:\Dataset_Preprocessed\Videos"
MODEL_DIR = r"C:\Users\User\Desktop\deepfake_project\models"
RESULTS_DIR = r"C:\Users\User\Desktop\deepfake_project\results"

IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 0
EPOCHS = 3
LR = 1e-5
PATIENCE = 2
SEED = 42

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# TRANSFORMS
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(5),
    transforms.ColorJitter(brightness=0.05, contrast=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

val_test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# DATASETS
train_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, "Train"), transform=train_transform)
val_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, "Validation"), transform=val_test_transform)
test_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, "Test"), transform=val_test_transform)

print("Class mapping:", train_dataset.class_to_idx)
print("Train samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print("Test samples:", len(test_dataset))

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

# MODEL
model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1)

image_best_model_path = os.path.join(MODEL_DIR, "best_model.pth")
model.load_state_dict(torch.load(image_best_model_path, map_location=device))
model = model.to(device)

criterion = nn.BCEWithLogitsLoss()

def unfreeze_for_video_finetune(model):
    for param in model.parameters():
        param.requires_grad = False

    for param in model.classifier.parameters():
        param.requires_grad = True

    for param in model.blocks[-1].parameters():
        param.requires_grad = True

    for param in model.blocks[-2].parameters():
        param.requires_grad = True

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

        probs = torch.sigmoid(outputs)
        preds = (probs >= 0.5).float()

        running_loss += loss.item() * images.size(0)
        all_labels.extend(labels.cpu().numpy().flatten())
        all_preds.extend(preds.cpu().numpy().flatten())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    epoch_f1 = f1_score(all_labels, all_preds, zero_division=0)

    return epoch_loss, epoch_acc, epoch_f1

def finetune_video(model, epochs, optimizer, best_model_path):
    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    patience_counter = 0
    history = []

    for epoch in range(epochs):
        start = time.time()

        train_loss, train_acc, train_f1 = run_epoch(model, train_loader, optimizer)
        val_loss, val_acc, val_f1 = run_epoch(model, val_loader, optimizer=None)

        elapsed = time.time() - start

        print(
            f"Video Fine-tune Epoch [{epoch+1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} F1: {train_f1:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f} | "
            f"Time: {elapsed/60:.2f} min"
        )

        history.append(["Video", epoch+1, train_loss, train_acc, train_f1, val_loss, val_acc, val_f1])

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(model.state_dict(), best_model_path)
            patience_counter = 0
            print(f"Best final model updated and saved to {best_model_path}")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print("Early stopping triggered.")
                break

    model.load_state_dict(best_weights)
    return model, history

def evaluate_test(model, loader):
    model.eval()
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            probs = torch.sigmoid(outputs)
            preds = (probs >= 0.5).float().cpu().numpy().flatten()

            all_preds.extend(preds)
            all_labels.extend(labels.numpy().flatten())

    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, zero_division=0)
    rec = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, zero_division=0)

    return acc, prec, rec, f1, cm, report

# VIDEO FINE-TUNING
unfreeze_for_video_finetune(model)
optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)

final_model_path = os.path.join(MODEL_DIR, "deepfake_detector_final.pth")
model, history = finetune_video(model, EPOCHS, optimizer, final_model_path)

# save last finetuned model too
last_video_model_path = os.path.join(MODEL_DIR, "last_video_finetune_model.pth")
torch.save(model.state_dict(), last_video_model_path)
print(f"Last video fine-tune model saved to {last_video_model_path}")

# save training log
csv_path = os.path.join(RESULTS_DIR, "video_finetune_log.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["stage", "epoch", "train_loss", "train_acc", "train_f1", "val_loss", "val_acc", "val_f1"])
    writer.writerows(history)
print(f"Video fine-tune log saved to {csv_path}")

# FINAL VIDEO TEST
best_model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1).to(device)
best_model.load_state_dict(torch.load(final_model_path, map_location=device))

acc, prec, rec, f1, cm, report = evaluate_test(best_model, test_loader)

print("\n===== FINAL VIDEO TEST RESULTS =====")
print(f"Accuracy : {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall : {rec:.4f}")
print(f"F1-score : {f1:.4f}")
print("Confusion Matrix:\n", cm)
print("\nClassification Report:\n", report)

report_path = os.path.join(RESULTS_DIR, "video_test_results.txt")
with open(report_path, "w") as f:
    f.write(f"Accuracy : {acc:.4f}\n")
    f.write(f"Precision: {prec:.4f}\n")
    f.write(f"Recall : {rec:.4f}\n")
    f.write(f"F1-score : {f1:.4f}\n")
    f.write(f"Confusion Matrix:\n{cm}\n\n")
    f.write(report)
print(f"Video test results saved to {report_path}")