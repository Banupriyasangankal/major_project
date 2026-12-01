import torch
import matplotlib.pyplot as plt
from pathlib import Path

OUTPUT = Path("report_graphs")
OUTPUT.mkdir(exist_ok=True)

MODELS = {
    "Dynamic_YOLO11n": "../teammate-models/best_dynamic_model_FIXED.pt",
    "Static_YOLO11n": "../teammate-models/best_static_model_FIXED.pt",
    "Pothole_YOLOv8s": "../teammate-models/pothole_best.pt",
}

def get_values(history, key):
    values = history.get(key, [])
    return [float(x) for x in values]

for name, path in MODELS.items():

    print(f"\nGenerating graphs for {name}")

    checkpoint = torch.load(
        path, map_location="cpu", weights_only=False
    )

    history = checkpoint["train_results"]

    epochs = get_values(history, "epoch")

    train_box = get_values(history, "train/box_loss")
    train_cls = get_values(history, "train/cls_loss")
    train_dfl = get_values(history, "train/dfl_loss")

    val_box = get_values(history, "val/box_loss")
    val_cls = get_values(history, "val/cls_loss")
    val_dfl = get_values(history, "val/dfl_loss")

    # Combined loss: sum of the three recorded loss components
    train_loss = [
        a + b + c for a, b, c in
        zip(train_box, train_cls, train_dfl)
    ]

    val_loss = [
        a + b + c for a, b, c in
        zip(val_box, val_cls, val_dfl)
    ]

    # Training and validation loss graph
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_loss, label="Training Loss")
    plt.plot(epochs, val_loss, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Combined Loss (Box + Classification + DFL)")
    plt.title(name + " - Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / f"{name}_loss.png", dpi=300
    )
    plt.close()

    # Precision, recall and mAP graph
    metrics = {
        "Precision": "metrics/precision(B)",
        "Recall": "metrics/recall(B)",
        "mAP@50": "metrics/mAP50(B)",
        "mAP@50-95": "metrics/mAP50-95(B)",
    }

    plt.figure(figsize=(10, 6))

    for label, key in metrics.items():
        values = get_values(history, key)
        if values:
            plt.plot(epochs[:len(values)], values, label=label)

    plt.xlabel("Epoch")
    plt.ylabel("Metric Value")
    plt.title(name + " - Validation Performance")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / f"{name}_metrics.png", dpi=300
    )
    plt.close()

    print("Saved loss and metric graphs.")

# Lane U-Net: only final validation metrics are available
lane_path = "../teammate-models/lane_best_FIXED.pt"
lane = torch.load(
    lane_path, map_location="cpu", weights_only=False
)

dice = float(lane["val_dice"])
iou = float(lane["val_iou"])

plt.figure(figsize=(8, 5))
plt.bar(["Validation Dice", "Validation IoU"], [dice, iou])
plt.ylim(0, 1)
plt.ylabel("Score")
plt.title("Lane U-Net - Stored Validation Metrics")
plt.tight_layout()
plt.savefig(OUTPUT / "Lane_UNet_validation_metrics.png", dpi=300)
plt.close()

print("\nAll available graphs saved in:", OUTPUT.resolve())
