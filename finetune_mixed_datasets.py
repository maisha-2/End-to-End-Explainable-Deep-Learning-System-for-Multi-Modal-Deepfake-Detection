import argparse
import copy
import csv
import random
import time
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import ImageFile
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from torch import nn, optim
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune the saved EfficientNet checkpoint on a mix of the original dataset and the new generalization dataset."
    )
    parser.add_argument(
        "--base-data-dir",
        type=Path,
        default=Path(r"D:\Dataset_Preprocessed\Images"),
        help="Original cropped/preprocessed dataset directory with Train/Validation/Test splits.",
    )
    parser.add_argument(
        "--extra-data-dir",
        type=Path,
        default=Path(r"D:\dataset_generalization_processed"),
        help="New processed generalization dataset directory with Train/Validation/Test splits.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models") / "best_model.pth",
        help="Starting checkpoint to resume from.",
    )
    parser.add_argument(
        "--positive-class",
        type=str,
        default="real",
        help="Class name that should map to output 1.0.",
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--base-train-per-class",
        type=int,
        default=3000,
        help="Optional cap for how many base training images to sample per class. Use 0 to keep the full base training set.",
    )
    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="Train only the classifier head instead of also unfreezing the final blocks.",
    )
    parser.add_argument(
        "--output-model",
        type=Path,
        default=Path("models") / "best_model_mixed_finetune.pth",
        help="Best mixed fine-tuned checkpoint path.",
    )
    parser.add_argument(
        "--last-model",
        type=Path,
        default=Path("models") / "last_model_mixed_finetune.pth",
        help="Last mixed fine-tuned checkpoint path.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=Path("results") / "mixed_finetune_log.csv",
        help="CSV log path.",
    )
    parser.add_argument(
        "--base-report-file",
        type=Path,
        default=Path("results") / "mixed_finetune_base_test_results.txt",
        help="Evaluation report path for the original dataset test split.",
    )
    parser.add_argument(
        "--extra-report-file",
        type=Path,
        default=Path("results") / "mixed_finetune_generalization_test_results.txt",
        help="Evaluation report path for the new dataset test split.",
    )
    return parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rename_classes(dataset, positive_class_name):
    class_lookup = {name.lower(): index for name, index in dataset.class_to_idx.items()}
    normalized_positive_name = positive_class_name.lower()

    if normalized_positive_name not in class_lookup:
        available_classes = ", ".join(dataset.class_to_idx.keys())
        raise ValueError(
            f"Positive class '{positive_class_name}' not found. Available classes: {available_classes}"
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


def build_transforms(image_size):
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(4),
        transforms.ColorJitter(brightness=0.06, contrast=0.06, saturation=0.04),
        transforms.RandomAffine(degrees=0, translate=(0.02, 0.02), scale=(0.98, 1.02)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_transform, eval_transform


def load_split_dataset(data_dir, split_name, transform, positive_class):
    split_dir = data_dir / split_name
    if not split_dir.exists():
        raise FileNotFoundError(f"Missing dataset split folder: {split_dir}")

    dataset = datasets.ImageFolder(split_dir, transform=transform)
    class_mapping = dict(dataset.class_to_idx)
    dataset = rename_classes(dataset, positive_class)
    return dataset, class_mapping


def maybe_limit_base_train_dataset(dataset, per_class_limit, seed):
    if per_class_limit is None or per_class_limit <= 0:
        return dataset

    grouped_indices = {0: [], 1: []}
    for index, target in enumerate(dataset.targets):
        grouped_indices[target].append(index)

    rng = random.Random(seed)
    selected_indices = []
    for target, indices in grouped_indices.items():
        if len(indices) <= per_class_limit:
            selected_indices.extend(indices)
            continue
        sampled = rng.sample(indices, per_class_limit)
        selected_indices.extend(sampled)

    selected_indices.sort()
    dataset.samples = [dataset.samples[index] for index in selected_indices]
    dataset.targets = [dataset.targets[index] for index in selected_indices]
    dataset.imgs = dataset.samples
    return dataset


def create_weighted_sampler(targets):
    class_counts = np.bincount(targets)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = [class_weights[target] for target in targets]
    return WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)


def build_model(device, checkpoint_path):
    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1)
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    return model.to(device)


def configure_trainable_layers(model, freeze_backbone):
    for param in model.parameters():
        param.requires_grad = False

    for param in model.classifier.parameters():
        param.requires_grad = True

    if not freeze_backbone:
        for param in model.blocks[-1].parameters():
            param.requires_grad = True
        for param in model.blocks[-2].parameters():
            param.requires_grad = True


def run_epoch(model, loader, device, criterion, optimizer=None):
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

    epoch_loss = running_loss / max(len(loader.dataset), 1)
    epoch_acc = accuracy_score(all_labels, all_preds)
    epoch_f1 = f1_score(all_labels, all_preds, zero_division=0)
    return epoch_loss, epoch_acc, epoch_f1


def evaluate(model, loader, device):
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
    report = classification_report(
        all_labels,
        all_preds,
        labels=[0, 1],
        zero_division=0,
        target_names=["fake", "real"],
    )
    return acc, prec, rec, f1, cm, report


def save_report(report_file, metrics):
    acc, prec, rec, f1, cm, report = metrics
    report_file.parent.mkdir(parents=True, exist_ok=True)
    with report_file.open("w") as handle:
        handle.write(f"Accuracy : {acc:.4f}\n")
        handle.write(f"Precision: {prec:.4f}\n")
        handle.write(f"Recall   : {rec:.4f}\n")
        handle.write(f"F1-score : {f1:.4f}\n")
        handle.write(f"Confusion Matrix:\n{cm}\n\n")
        handle.write(report)


def main():
    args = parse_args()
    seed_everything(args.seed)

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_transform, eval_transform = build_transforms(args.image_size)

    base_train, base_train_mapping = load_split_dataset(args.base_data_dir, "Train", train_transform, args.positive_class)
    base_val, _ = load_split_dataset(args.base_data_dir, "Validation", eval_transform, args.positive_class)
    base_test, _ = load_split_dataset(args.base_data_dir, "Test", eval_transform, args.positive_class)

    extra_train, extra_train_mapping = load_split_dataset(args.extra_data_dir, "Train", train_transform, args.positive_class)
    extra_val, _ = load_split_dataset(args.extra_data_dir, "Validation", eval_transform, args.positive_class)
    extra_test, _ = load_split_dataset(args.extra_data_dir, "Test", eval_transform, args.positive_class)

    full_base_train_size = len(base_train)
    base_train = maybe_limit_base_train_dataset(base_train, args.base_train_per_class, args.seed)

    train_dataset = ConcatDataset([base_train, extra_train])
    val_dataset = ConcatDataset([base_val, extra_val])

    train_targets = list(base_train.targets) + list(extra_train.targets)

    print(f"Base train mapping: {base_train_mapping}")
    print(f"Extra train mapping: {extra_train_mapping}")
    print(f"Positive class for output=1: {args.positive_class}")
    print(f"Base train samples used: {len(base_train)} (from {full_base_train_size})")
    print(f"Extra train samples: {len(extra_train)}")
    print(f"Combined train samples: {len(train_dataset)}")
    print(f"Combined validation samples: {len(val_dataset)}")
    print(f"Base test samples: {len(base_test)}")
    print(f"Generalization test samples: {len(extra_test)}")

    sampler = create_weighted_sampler(train_targets)
    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    base_test_loader = DataLoader(
        base_test,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    extra_test_loader = DataLoader(
        extra_test,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    model = build_model(device, args.checkpoint)
    configure_trainable_layers(model, args.freeze_backbone)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(
        filter(lambda param: param.requires_grad, model.parameters()),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    history = []
    patience_counter = 0

    for epoch in range(args.epochs):
        start_time = time.time()
        train_loss, train_acc, train_f1 = run_epoch(model, train_loader, device, criterion, optimizer)
        val_loss, val_acc, val_f1 = run_epoch(model, val_loader, device, criterion)
        elapsed_minutes = (time.time() - start_time) / 60

        history.append([epoch + 1, train_loss, train_acc, train_f1, val_loss, val_acc, val_f1])
        print(
            f"Epoch [{epoch + 1}/{args.epochs}] "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} F1: {train_f1:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f} | "
            f"Time: {elapsed_minutes:.2f} min"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            args.output_model.parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_weights, args.output_model)
            patience_counter = 0
            print(f"Saved new best checkpoint to {args.output_model}")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print("Early stopping triggered.")
                break

    model.load_state_dict(best_weights)

    args.last_model.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.last_model)
    print(f"Saved last checkpoint to {args.last_model}")

    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    with args.log_file.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "train_loss", "train_acc", "train_f1", "val_loss", "val_acc", "val_f1"])
        writer.writerows(history)
    print(f"Saved training log to {args.log_file}")

    best_model = build_model(device, args.output_model)

    base_metrics = evaluate(best_model, base_test_loader, device)
    extra_metrics = evaluate(best_model, extra_test_loader, device)

    save_report(args.base_report_file, base_metrics)
    save_report(args.extra_report_file, extra_metrics)

    base_acc, base_prec, base_rec, base_f1, _, _ = base_metrics
    extra_acc, extra_prec, extra_rec, extra_f1, _, _ = extra_metrics

    print("\n===== ORIGINAL TEST RESULTS =====")
    print(f"Accuracy : {base_acc:.4f}")
    print(f"Precision: {base_prec:.4f}")
    print(f"Recall   : {base_rec:.4f}")
    print(f"F1-score : {base_f1:.4f}")
    print(f"Saved original test report to {args.base_report_file}")

    print("\n===== GENERALIZATION TEST RESULTS =====")
    print(f"Accuracy : {extra_acc:.4f}")
    print(f"Precision: {extra_prec:.4f}")
    print(f"Recall   : {extra_rec:.4f}")
    print(f"F1-score : {extra_f1:.4f}")
    print(f"Saved generalization test report to {args.extra_report_file}")


if __name__ == "__main__":
    main()
