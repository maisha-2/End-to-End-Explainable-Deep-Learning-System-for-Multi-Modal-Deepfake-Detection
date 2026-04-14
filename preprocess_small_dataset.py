import argparse
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".avif"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Verify, optionally face-crop, and split a small deepfake dataset into Train/Validation/Test."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Folder that contains one subfolder per class, for example: raw_dataset/real and raw_dataset/fake",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data") / "small_finetune_dataset",
        help="Destination for the split dataset.",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=["real", "fake"],
        help="Class subfolder names to process.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--face-crop",
        action="store_true",
        help="Try to detect and crop the main face using MediaPipe before saving.",
    )
    parser.add_argument(
        "--drop-no-face",
        action="store_true",
        help="Only valid with --face-crop. Skip images where no face is detected.",
    )
    return parser.parse_args()


def validate_split_args(args):
    ratio_sum = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError("train/val/test ratios must sum to 1.0")
    if args.drop_no_face and not args.face_crop:
        raise ValueError("--drop-no-face requires --face-crop")


def list_images(class_dir: Path):
    return sorted(
        path
        for path in class_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def split_items(items, train_ratio, val_ratio):
    total = len(items)
    train_count = int(total * train_ratio)
    val_count = int(total * val_ratio)
    test_count = total - train_count - val_count

    if total >= 3:
        if train_count == 0:
            train_count = 1
        if val_count == 0:
            val_count = 1
        test_count = total - train_count - val_count
        if test_count == 0:
            test_count = 1
            if train_count > val_count:
                train_count -= 1
            else:
                val_count -= 1

    return {
        "Train": items[:train_count],
        "Validation": items[train_count : train_count + val_count],
        "Test": items[train_count + val_count :],
    }


def build_face_detector():
    import mediapipe as mp
    import numpy as np

    face_detection = mp.solutions.face_detection.FaceDetection(
        model_selection=1,
        min_detection_confidence=0.5,
    )

    def crop_face(image: Image.Image):
        rgb = image.convert("RGB")
        image_np = np.array(rgb)
        height, width, _ = image_np.shape

        results = face_detection.process(image_np)
        if not results.detections:
            return None

        best_detection = max(results.detections, key=lambda item: item.score[0])
        bbox = best_detection.location_data.relative_bounding_box

        x = int(bbox.xmin * width)
        y = int(bbox.ymin * height)
        box_w = int(bbox.width * width)
        box_h = int(bbox.height * height)

        pad_x = int(0.15 * box_w)
        pad_y = int(0.15 * box_h)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(width, x + box_w + pad_x)
        y2 = min(height, y + box_h + pad_y)

        if x2 <= x1 or y2 <= y1:
            return None

        return Image.fromarray(image_np[y1:y2, x1:x2])

    return face_detection, crop_face


def make_output_name(source_path: Path):
    safe_name = "__".join(source_path.with_suffix("").parts)
    return f"{safe_name}.jpg"


def save_processed_image(source_path: Path, destination_path: Path, crop_face_fn=None):
    with Image.open(source_path) as img:
        rgb_image = img.convert("RGB")

        if crop_face_fn is not None:
            face_image = crop_face_fn(rgb_image)
            if face_image is None:
                return False
            rgb_image = face_image.convert("RGB")

        destination_path.parent.mkdir(parents=True, exist_ok=True)
        rgb_image.save(destination_path, format="JPEG", quality=95)
    return True


def main():
    args = parse_args()
    validate_split_args(args)

    random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    face_detector = None
    crop_face_fn = None
    if args.face_crop:
        face_detector, crop_face_fn = build_face_detector()

    summary = defaultdict(lambda: defaultdict(int))

    try:
        for class_name in args.classes:
            class_dir = args.input_dir / class_name
            if not class_dir.exists():
                raise FileNotFoundError(f"Missing class folder: {class_dir}")

            images = list_images(class_dir)
            if not images:
                raise ValueError(f"No images found in {class_dir}")

            random.shuffle(images)
            split_map = split_items(images, args.train_ratio, args.val_ratio)

            for split_name, split_paths in split_map.items():
                for source_path in split_paths:
                    output_name = make_output_name(source_path.relative_to(args.input_dir))
                    destination_path = args.output_dir / split_name / class_name / output_name

                    try:
                        saved = save_processed_image(source_path, destination_path, crop_face_fn)
                    except Exception as exc:
                        print(f"Skipped unreadable image: {source_path} ({exc})")
                        continue

                    if not saved:
                        if args.drop_no_face:
                            print(f"Skipped no-face image: {source_path}")
                            continue

                        destination_path.parent.mkdir(parents=True, exist_ok=True)
                        with Image.open(source_path) as img:
                            img.convert("RGB").save(destination_path, format="JPEG", quality=95)

                    summary[split_name][class_name] += 1

        print("\nFinished preprocessing dataset.")
        print(f"Output directory: {args.output_dir.resolve()}")
        for split_name in ("Train", "Validation", "Test"):
            split_total = sum(summary[split_name].values())
            print(f"\n{split_name}: {split_total} images")
            for class_name in args.classes:
                print(f"  {class_name}: {summary[split_name][class_name]}")
    finally:
        if face_detector is not None:
            face_detector.close()


if __name__ == "__main__":
    main()
