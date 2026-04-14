import json
import shutil
from datetime import datetime
from pathlib import Path

# =========================
# PATHS
# =========================
FEEDBACK_DIR  = Path(__file__).resolve().parent / "feedback_data"
FEEDBACK_LOG  = FEEDBACK_DIR / "feedback_log.json"
CORRECT_DIR   = FEEDBACK_DIR / "confirmed_correct"
WRONG_DIR     = FEEDBACK_DIR / "corrections"
UNSURE_DIR    = FEEDBACK_DIR / "uncertain"

def setup_feedback_dirs():
    for folder in [
        CORRECT_DIR / "real",
        CORRECT_DIR / "fake",
        WRONG_DIR   / "real",
        WRONG_DIR   / "fake",
        UNSURE_DIR,
    ]:
        folder.mkdir(parents=True, exist_ok=True)

    if not FEEDBACK_LOG.exists():
        FEEDBACK_LOG.write_text(json.dumps([]))


def save_feedback(face_image, predicted_label, feedback_type, correct_label=None,
                  confidence=None, file_name="upload"):
    """
    Save face crop + feedback entry.

    feedback_type: "correct" | "correction" | "unsure"
    predicted_label: "REAL" | "FAKE" | "UNCERTAIN"
    correct_label:   "Authentic" | "Deepfake"  (only needed for corrections)
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    safe_stem = Path(file_name).stem[:40]
    save_name = f"{timestamp}_{safe_stem}.jpg"

    if feedback_type == "correct":
        folder = CORRECT_DIR / ("real" if predicted_label == "REAL" else "fake")
    elif feedback_type == "correction" and correct_label is not None:
        folder = WRONG_DIR / ("real" if correct_label == "Authentic" else "fake")
    else:
        folder = UNSURE_DIR

    save_path = folder / save_name
    face_image.save(str(save_path), "JPEG", quality=95)

    entry = {
        "timestamp":      timestamp,
        "file_name":      file_name,
        "saved_as":       str(save_path),
        "predicted":      predicted_label,
        "feedback_type":  feedback_type,
        "correct_label":  correct_label,
        "confidence":     round(confidence, 4) if confidence is not None else None,
    }

    existing = json.loads(FEEDBACK_LOG.read_text())
    existing.append(entry)
    FEEDBACK_LOG.write_text(json.dumps(existing, indent=2))


def get_feedback_stats():
    if not FEEDBACK_LOG.exists():
        return None

    entries = json.loads(FEEDBACK_LOG.read_text())
    if not entries:
        return {"total": 0, "correct": 0, "corrections": 0, "unsure": 0, "accuracy": 0}

    total       = len(entries)
    correct     = sum(1 for e in entries if e["feedback_type"] == "correct")
    corrections = sum(1 for e in entries if e["feedback_type"] == "correction")
    unsure      = sum(1 for e in entries if e["feedback_type"] == "unsure")
    accuracy    = round(correct / (correct + corrections) * 100, 1) if (correct + corrections) > 0 else 0

    return {
        "total":       total,
        "correct":     correct,
        "corrections": corrections,
        "unsure":      unsure,
        "accuracy":    accuracy,
    }
