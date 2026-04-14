"""
Deepfake Detection System — Training Results Visualisation
Generates figures from saved training logs and test results.

Run from project root:
    python3.11 visualize_results.py

Figures saved to: results/figures/
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
RESULTS = Path(__file__).resolve().parent / "results"
OUTPUT  = RESULTS / "figures"
OUTPUT.mkdir(exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":        "DejaVu Sans",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          True,
    "grid.alpha":         0.25,
    "axes.labelsize":     11,
    "axes.titlesize":     12,
    "axes.titleweight":   "bold",
    "legend.fontsize":    9,
    "figure.dpi":         150,
})
C_TRAIN  = "#6366f1"   # indigo — train
C_VAL    = "#f59e0b"   # amber  — validation
C_ACCENT = "#10b981"   # emerald

# ── Load CSVs ─────────────────────────────────────────────────────────────
stage2  = pd.read_csv(RESULTS / "stage2_training_log.csv")
genft   = pd.read_csv(RESULTS / "generalization_finetune_log.csv")
videoft = pd.read_csv(RESULTS / "video_finetune_log.csv")
sft     = pd.read_csv(RESULTS / "small_finetune_log.csv")
sftf    = pd.read_csv(RESULTS / "small_finetune_frozen_log.csv")

# ─────────────────────────────────────────────────────────────────────────
# FIGURE 1 — Main Training Curves (Stage 2 → Generalisation fine-tune)
# ─────────────────────────────────────────────────────────────────────────
fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(13, 4.8))
fig.suptitle("EfficientNet-B0 — Full-Dataset Training Curves", fontsize=14, fontweight="bold")

n_s2 = len(stage2)
s2_epochs  = stage2["epoch"].values                    # 1-5
gen_epochs = genft["epoch"].values + n_s2              # 6-13

# Loss
ax_loss.plot(s2_epochs,  stage2["train_loss"], "o-", color=C_TRAIN, lw=1.8, ms=5, label="Train loss")
ax_loss.plot(s2_epochs,  stage2["val_loss"],   "s--", color=C_VAL,   lw=1.8, ms=5, label="Val loss")
ax_loss.plot(gen_epochs, genft["train_loss"],  "o-", color=C_TRAIN, lw=1.8, ms=5)
ax_loss.plot(gen_epochs, genft["val_loss"],    "s--", color=C_VAL,   lw=1.8, ms=5)

# Accuracy
ax_acc.plot(s2_epochs,  stage2["train_acc"], "o-", color=C_TRAIN, lw=1.8, ms=5, label="Train acc")
ax_acc.plot(s2_epochs,  stage2["val_acc"],   "s--", color=C_VAL,   lw=1.8, ms=5, label="Val acc")
ax_acc.plot(gen_epochs, genft["train_acc"],  "o-", color=C_TRAIN, lw=1.8, ms=5)
ax_acc.plot(gen_epochs, genft["val_acc"],    "s--", color=C_VAL,   lw=1.8, ms=5)

# Phase divider
for ax in (ax_loss, ax_acc):
    ax.axvline(n_s2 + 0.5, color="gray", linestyle=":", lw=1.3, alpha=0.7)
    ax.set_xlabel("Epoch")
    ax.legend(loc="upper right")

ax_loss.set_title("Loss")
ax_loss.text(1.5, ax_loss.get_ylim()[0] + 0.005, "Stage 2", fontsize=8.5, color="gray")
ax_loss.text(n_s2 + 0.8, ax_loss.get_ylim()[0] + 0.005, "Gen. fine-tune", fontsize=8.5, color="gray")

ax_acc.set_title("Accuracy")
ax_acc.set_ylim(0.85, 1.0)
ax_acc.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v*100:.0f}%"))
ax_acc.text(1.5, 0.856, "Stage 2", fontsize=8.5, color="gray")
ax_acc.text(n_s2 + 0.8, 0.856, "Gen. fine-tune", fontsize=8.5, color="gray")

plt.tight_layout()
plt.savefig(OUTPUT / "fig1_training_curves.png", bbox_inches="tight")
print("✓  fig1_training_curves.png")

# ─────────────────────────────────────────────────────────────────────────
# FIGURE 2 — Video Fine-Tune Curves
# ─────────────────────────────────────────────────────────────────────────
fig, (ax_loss2, ax_acc2) = plt.subplots(1, 2, figsize=(10, 4))
fig.suptitle("Video Fine-Tuning Curves", fontsize=14, fontweight="bold")

epochs_v = videoft["epoch"].values

ax_loss2.plot(epochs_v, videoft["train_loss"], "o-", color=C_TRAIN, lw=1.8, ms=6, label="Train loss")
ax_loss2.plot(epochs_v, videoft["val_loss"],   "s--", color=C_VAL,   lw=1.8, ms=6, label="Val loss")
ax_loss2.set_title("Loss"); ax_loss2.set_xlabel("Epoch"); ax_loss2.legend()

ax_acc2.plot(epochs_v, videoft["train_acc"], "o-", color=C_TRAIN, lw=1.8, ms=6, label="Train acc")
ax_acc2.plot(epochs_v, videoft["val_acc"],   "s--", color=C_VAL,   lw=1.8, ms=6, label="Val acc")
ax_acc2.set_title("Accuracy"); ax_acc2.set_xlabel("Epoch"); ax_acc2.legend()
ax_acc2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v*100:.0f}%"))

plt.tight_layout()
plt.savefig(OUTPUT / "fig2_video_finetune_curves.png", bbox_inches="tight")
print("✓  fig2_video_finetune_curves.png")

# ─────────────────────────────────────────────────────────────────────────
# FIGURE 3 — Model Performance Comparison
# ─────────────────────────────────────────────────────────────────────────
models = [
    "Frozen baseline\n(small dataset)",
    "Fine-tuned\n(small dataset)",
    "Full model\n(original test)",
    "Video model\n(video frames)",
    "Gen. fine-tuned\n(gen. test)",
]
accuracy = [0.500, 0.538, 0.9732, 0.9035, 0.6154]
f1_score = [0.519, 0.538, 0.9741, 0.9053, 0.6429]

x    = np.arange(len(models))
w    = 0.35
cols = ["#d1d5db", "#9ca3af", C_ACCENT, C_TRAIN, C_VAL]

fig, ax = plt.subplots(figsize=(12, 5.5))
bars_acc = ax.bar(x - w/2, accuracy, w, label="Accuracy", color=cols, edgecolor="white", linewidth=0.8)
bars_f1  = ax.bar(x + w/2, f1_score, w, label="F1-score",  color=cols, edgecolor="white", linewidth=0.8, alpha=0.6)

# Value labels
for bar in list(bars_acc) + list(bars_f1):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.01,
            f"{h*100:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="600")

ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=9.5)
ax.set_ylabel("Score")
ax.set_ylim(0, 1.12)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v*100:.0f}%"))
ax.set_title("Model Performance Comparison Across Experiments", fontsize=13)
ax.axhline(0.5, color="red", linestyle="--", lw=1, alpha=0.4, label="Random baseline (50%)")

# Custom legend
patches = [
    mpatches.Patch(color=cols[2], label="Full model — original test"),
    mpatches.Patch(color=cols[3], label="Video model — video frames"),
    mpatches.Patch(color=cols[4], label="Gen. fine-tuned — gen. test"),
    mpatches.Patch(color="gray",  alpha=0.5, label="Early experiments"),
]
solid_patch = mpatches.Patch(facecolor="white", edgecolor="gray", label="Solid = Accuracy")
hatch_patch = mpatches.Patch(facecolor="white", edgecolor="gray", alpha=0.6, label="Faded = F1-score")
ax.legend(handles=patches + [solid_patch, hatch_patch], loc="upper left", fontsize=8.5, ncol=2)

plt.tight_layout()
plt.savefig(OUTPUT / "fig3_model_comparison.png", bbox_inches="tight")
print("✓  fig3_model_comparison.png")

# ─────────────────────────────────────────────────────────────────────────
# FIGURE 4 — Confusion Matrices
# ─────────────────────────────────────────────────────────────────────────
cms = [
    {
        "matrix": np.array([[6926, 262], [133, 7440]]),
        "title":  "Final Model\n(Original test, n=14 761)",
        "acc":    "97.3%",
    },
    {
        "matrix": np.array([[1674, 163], [202, 1745]]),
        "title":  "Video Model\n(Video frames, n=3 784)",
        "acc":    "90.4%",
    },
    {
        "matrix": np.array([[7, 6], [4, 9]]),
        "title":  "Gen. Fine-Tuned\n(Cross-domain, n=26)",
        "acc":    "61.5%",
    },
]

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
fig.suptitle("Confusion Matrices", fontsize=14, fontweight="bold")

for ax, cm_data in zip(axes, cms):
    cm   = cm_data["matrix"]
    norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)  # row-normalised

    sns.heatmap(norm, annot=False, fmt=".2f", cmap="Blues",
                xticklabels=["Real", "Fake"],
                yticklabels=["Real", "Fake"],
                ax=ax, linewidths=0.5, linecolor="white",
                vmin=0, vmax=1, cbar=False)

    # Annotate cells with count + %
    for i in range(2):
        for j in range(2):
            txt = f"{cm[i,j]:,}\n({norm[i,j]*100:.1f}%)"
            colour = "white" if norm[i,j] > 0.5 else "#1e293b"
            ax.text(j + 0.5, i + 0.5, txt, ha="center", va="center",
                    fontsize=10, fontweight="bold", color=colour)

    ax.set_title(f"{cm_data['title']}\nAccuracy: {cm_data['acc']}", fontsize=10)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.tight_layout()
plt.savefig(OUTPUT / "fig4_confusion_matrices.png", bbox_inches="tight")
print("✓  fig4_confusion_matrices.png")

# ─────────────────────────────────────────────────────────────────────────
# FIGURE 5 — Generalisation Gap Summary
# ─────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4.5))

categories = ["Original\ntest set", "Cross-domain\n(gen. test)"]
values     = [97.3, 61.5]
bar_colors = [C_ACCENT, C_VAL]

bars = ax.bar(categories, values, color=bar_colors, width=0.4,
              edgecolor="white", linewidth=1.5)

for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.8,
            f"{val}%", ha="center", va="bottom", fontsize=14, fontweight="800")

ax.set_ylim(0, 110)
ax.set_ylabel("Accuracy (%)")
ax.set_title("Generalisation Gap — Same Architecture, Different Domain", fontsize=12)
ax.axhline(50, color="red", linestyle="--", lw=1.2, alpha=0.5, label="Random chance (50%)")
ax.legend(fontsize=9)

# Gap annotation
ax.annotate("", xy=(1, 61.5), xytext=(0, 97.3),
            arrowprops=dict(arrowstyle="<->", color="gray", lw=1.5))
ax.text(0.5, 80, f"−{97.3-61.5:.1f} pp\ngap", ha="center", fontsize=10,
        color="gray", fontweight="600")

plt.tight_layout()
plt.savefig(OUTPUT / "fig5_generalisation_gap.png", bbox_inches="tight")
print("✓  fig5_generalisation_gap.png")

# ─────────────────────────────────────────────────────────────────────────
print(f"\nAll figures saved to: {OUTPUT.resolve()}")
plt.show()
