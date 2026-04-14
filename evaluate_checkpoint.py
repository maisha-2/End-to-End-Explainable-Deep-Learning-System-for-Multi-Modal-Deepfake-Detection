import argparse
from pathlib import Path

import timm
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a saved EfficientNet checkpoint on a processed deepfake dataset."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Processed dataset directory with Train/Validation/Test subfolders.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Checkpoint path to evaluate.",
    )
    parser.add_argument(
        "--split",
        choices=["Train", "Validation", "Test"],
        default="Test",
        help="Dataset split to evaluate.",
    )
    parser.add_argument(
        "--positive-class",
        type=str,
        default="real",
        help="Class name that should map to output 1.0.",
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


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


def build_loader(data_dir, split, image_size, batch_size, num_workers, positive_class):
    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    dataset = datasets.ImageFolder(data_dir / split, transform=eval_transform)
    class_mapping = dict(dataset.class_to_idx)
    dataset = rename_classes(dataset, positive_class)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return dataset, loader, class_mapping


def build_model(checkpoint_path, device):
    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1)
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    return model.to(device)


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


def main():
    args = parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    split_dir = args.data_dir / args.split
    if not split_dir.exists():
        raise FileNotFoundError(f"Dataset split folder not found: {split_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    dataset, loader, class_mapping = build_loader(
        args.data_dir,
        args.split,
        args.image_size,
        args.batch_size,
        args.num_workers,
        args.positive_class,
    )

    print(f"Evaluating split: {args.split}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Original class mapping: {class_mapping}")
    print(f"Positive class for output=1: {args.positive_class}")
    print(f"Samples: {len(dataset)}")

    model = build_model(args.checkpoint, device)
    acc, prec, rec, f1, cm, report = evaluate(model, loader, device)

    print("\n===== EVALUATION RESULTS =====")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"Confusion Matrix:\n{cm}")
    print(f"\nClassification Report:\n{report}")


if __name__ == "__main__":
    main()
