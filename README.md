# Deepfake Detection System

A deepfake detection web application built as a capstone project. Uses a fine-tuned **EfficientNet-B0** model to analyse images and videos for signs of facial manipulation, with LLM-generated explanations, Grad-CAM heatmaps, and a human-in-the-loop feedback system.

---

## Features

- **Image & video detection** — supports JPG, PNG, AVIF, WEBP, MP4, MOV
- **Face detection** — MediaPipe crops the face region before classification
- **Grad-CAM heatmap** — highlights which facial regions influenced the prediction
- **LLM explanation** — Groq (Llama 4 Scout vision) generates a natural-language analysis of the result
- **Feedback system** — users can confirm or correct predictions; corrections are saved for future retraining
- **Clipboard paste** — paste images directly from clipboard

## Model Performance

| Test Set | Accuracy | F1-score |
|---|---|---|
| Original test (14 761 samples) | 97.3% | 97.4% |
| Video frames (3 784 frames) | 90.4% | 90.5% |
| Cross-domain generalisation | 61.5% | 64.3% |

Architecture: EfficientNet-B0 via `timm`, trained on FaceForensics++ based data.

---

## Setup

### Requirements

- Python 3.11
- A [Groq API key](https://console.groq.com/) (free tier works)

### Install dependencies

```bash
pip install -r requirements.txt
```

### Configure environment

```bash
cp web-app/.env.example web-app/.env
# Edit web-app/.env and add your GROQ_API_KEY
```

### Model weights

The trained model (`best_model_generalized.pth`) is not included in this repo due to file size.  
Place it at:
```
web-app/models/best_model_generalized.pth
```

### Run the app

```bash
cd web-app
python3.11 -m streamlit run app.py
```

---

## Project Structure

```
├── web-app/
│   ├── app.py                  # Main Streamlit app
│   ├── feedback_system.py      # Feedback saving & stats
│   ├── models/                 # Model weights (not in repo)
│   └── .env.example            # Environment variable template
├── results/
│   ├── *.csv                   # Training logs (loss, accuracy, F1 per epoch)
│   └── *_test_results.txt      # Final evaluation results
├── visualize_results.py        # Generates training charts from results/
├── train_model.py              # Initial training script
├── stage2_finetune.py          # Stage 2 full fine-tuning
├── finetune_generalization.py  # Cross-domain generalisation fine-tuning
├── video_finetune.py           # Video-specific fine-tuning
└── requirements.txt
```

---

## Training Visualisations

To regenerate the training charts from saved logs:

```bash
python3.11 visualize_results.py
# Figures saved to results/figures/
```

---

## Limitations

- Optimised for face-swap deepfakes consistent with training data (FaceForensics++)
- Performance drops on out-of-distribution content (newer generation tools, unusual lighting)
- Video analysis is frame-by-frame — temporal consistency is not modelled
