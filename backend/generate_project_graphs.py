import torch
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "backend" / "report_graphs"
OUTPUT.mkdir(parents=True, exist_ok=True)

MODELS = {
    "Dynamic YOLO11n": ROOT / "teammate-models/best_dynamic_model_FIXED.pt",
    "Static YOLO11n": ROOT / "teammate-models/best_static_model_FIXED.pt",
    "Pothole YOLOv8s": ROOT / "teammate-models/pothole_best.pt",
}

def get_values(results, key):
    values = results.get(key, [])
    if hasattr(values, "tolist"):
        values = values.tolist()
    return [float(v) for v in values]

histories = {}

for name, path in MODELS.items():
    if not path.exists():
        print(f"Checkpoint not found: {path}")
        continue

    checkpoint = torch.load(
        path, map_location="cpu", weights_only=False
    )
    results = checkpoint.get("train_results", {})

    if not isinstance(results, dict):
        print(f"No usable training history: {name}")
        continue

    histories[name] = results
    print(f"Loaded {name}: {len(results.get('epoch', []))} epochs")

# --------------------------------------------------
# GRAPH 1: Validation performance during training
# --------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
metrics = [
    ("metrics/precision(B)", "Precision"),
    ("metrics/recall(B)", "Recall"),
    ("metrics/mAP50(B)", "mAP@50"),
    ("metrics/mAP50-95(B)", "mAP@50–95"),
]

for ax, (name, results) in zip(axes, histories.items()):
    for key, label in metrics:
        values = get_values(results, key)
        if values:
            ax.plot(range(1, len(values) + 1), values, label=label)

    ax.set_title(name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation metric")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

fig.suptitle(
    "Road Safety Detection System – Validation Performance",
    fontsize=15
)
fig.text(
    0.5, 0.015,
    "Lane U-Net final validation: Dice = 74.64%, IoU = 61.51% "
    "(epoch history unavailable)",
    ha="center", fontsize=10
)
plt.tight_layout(rect=[0, 0.06, 1, 0.92])
fig.savefig(OUTPUT / "Project_Combined_Performance.png", dpi=300)
plt.close(fig)

# --------------------------------------------------
# GRAPH 2: Training and validation loss
# --------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, (name, results) in zip(axes, histories.items()):
    train_box = get_values(results, "train/box_loss")
    train_cls = get_values(results, "train/cls_loss")
    train_dfl = get_values(results, "train/dfl_loss")

    val_box = get_values(results, "val/box_loss")
    val_cls = get_values(results, "val/cls_loss")
    val_dfl = get_values(results, "val/dfl_loss")

    if train_box and train_cls and train_dfl:
        n = min(len(train_box), len(train_cls), len(train_dfl))
        train_total = [
            train_box[i] + train_cls[i] + train_dfl[i]
            for i in range(n)
        ]
        ax.plot(range(1, n + 1), train_total, label="Training loss")

    if val_box and val_cls and val_dfl:
        n = min(len(val_box), len(val_cls), len(val_dfl))
        val_total = [
            val_box[i] + val_cls[i] + val_dfl[i]
            for i in range(n)
        ]
        ax.plot(range(1, n + 1), val_total, label="Validation loss")

    ax.set_title(name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Combined loss (box + cls + DFL)")
    ax.grid(True, alpha=0.3)
    ax.legend()

fig.suptitle(
    "Road Safety Detection System – Training and Validation Loss",
    fontsize=15
)
fig.text(
    0.5, 0.015,
    "Lane U-Net epoch-wise loss history was not available in its checkpoint.",
    ha="center", fontsize=10
)
plt.tight_layout(rect=[0, 0.05, 1, 0.92])
fig.savefig(OUTPUT / "Project_Combined_Loss.png", dpi=300)
plt.close(fig)

print("\nProject graphs saved in:", OUTPUT)
print("1. Project_Combined_Performance.png")
print("2. Project_Combined_Loss.png")
