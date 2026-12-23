
from pathlib import Path
import random
import yaml
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet50, ResNet50_Weights

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    cohen_kappa_score,
    confusion_matrix,
    classification_report
)

# ==================================================
# 1. LOAD CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "baseline_resnet50_training.yaml"

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

ROOT = PROJECT_ROOT / config["dataset"]["raw_dir"]
PROCESSED = PROJECT_ROOT / config["dataset"]["processed_dir"]

CHECKPOINT_DIR = PROJECT_ROOT / config["checkpoint"]["directory"]
LOG_DIR = PROJECT_ROOT / config["output"]["log_dir"]
OUTPUT_DIR = PROJECT_ROOT / config["output"]["table_dir"]

for directory in [CHECKPOINT_DIR, LOG_DIR, OUTPUT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if DEVICE.type != "cuda":
    raise RuntimeError("CUDA GPU tidak tersedia. Training dibatalkan.")

# ==================================================
# 2. REPRODUCIBILITY
# ==================================================

SEED = config["project"]["seed"]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ==================================================
# 3. DATASET
# ==================================================

class APTOSDataset(Dataset):

    def __init__(self, dataframe, image_dir):
        self.data = dataframe.reset_index(drop=True)
        self.image_dir = Path(image_dir)

        self.mean = torch.tensor(
            [0.485, 0.456, 0.406]
        ).view(3, 1, 1)

        self.std = torch.tensor(
            [0.229, 0.224, 0.225]
        ).view(3, 1, 1)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_id = str(row["id_code"])
        label = int(row["diagnosis"])

        path = self.image_dir / f"{image_id}.png"

        image = cv2.imread(str(path))

        if image is None:
            raise RuntimeError(f"Image not found: {path}")

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        h, w = image.shape[:2]
        target_height, target_width = config["preprocessing"]["image_size"]

        scale = min(target_width / w, target_height / h)

        new_w = max(1, round(w * scale))
        new_h = max(1, round(h * scale))

        interpolation = (
            cv2.INTER_AREA if scale < 1
            else cv2.INTER_CUBIC
        )

        resized = cv2.resize(
            image,
            (new_w, new_h),
            interpolation=interpolation
        )

        canvas = np.zeros(
            (target_height, target_width, 3),
            dtype=np.uint8
        )

        left = (target_width - new_w) // 2
        top = (target_height - new_h) // 2

        canvas[
            top:top + new_h,
            left:left + new_w
        ] = resized

        tensor = torch.from_numpy(
            np.ascontiguousarray(canvas.transpose(2, 0, 1))
        ).float() / 255.0

        # ImageNet normalization
        tensor = (tensor - self.mean) / self.std

        return tensor, label, image_id


# ==================================================
# 4. LOAD MANIFEST
# ==================================================

manifest_path = PROCESSED / config["dataset"]["manifest"]

manifest = pd.read_csv(manifest_path)

train_df = manifest[
    manifest["split"] == "train"
].copy()

val_df = manifest[
    manifest["split"] == "validation"
].copy()

assert len(train_df) == config["dataset"]["train_images"]
assert len(val_df) == config["dataset"]["validation_images"]

train_dataset = APTOSDataset(
    train_df,
    ROOT / "train_images"
)

val_dataset = APTOSDataset(
    val_df,
    ROOT / "train_images"
)

BATCH_SIZE = config["training"]["batch_size"]
NUM_WORKERS = config["training"]["num_workers"]

generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    generator=generator
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True
)

# ==================================================
# 5. MODEL
# ==================================================

torch.hub.set_dir(str(CHECKPOINT_DIR / "torch_hub"))

weights = (
    getattr(ResNet50_Weights, config["model"]["weights"])
    if config["model"]["pretrained"]
    else None
)

model = resnet50(weights=weights)

model.fc = nn.Linear(
    model.fc.in_features,
    config["model"]["num_classes"]
)

model = model.to(DEVICE)

# ==================================================
# 6. OPTIMIZER AND LOSS
# ==================================================

backbone_params = [
    p for name, p in model.named_parameters()
    if not name.startswith("fc.")
]

classifier_params = list(model.fc.parameters())

optimizer = torch.optim.AdamW(
    [
        {
            "params": backbone_params,
            "lr": config["training"]["backbone_lr"]
        },
        {
            "params": classifier_params,
            "lr": config["training"]["classifier_lr"]
        }
    ],
    weight_decay=config["training"]["weight_decay"]
)

criterion = getattr(nn, config["training"]["loss"])()

use_amp = (
    DEVICE.type == "cuda"
    and config["training"]["mixed_precision"] == "FP16"
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=use_amp
)

scheduler_class = getattr(
    torch.optim.lr_scheduler,
    config["scheduler"]["name"]
)

scheduler = scheduler_class(
    optimizer,
    mode=config["scheduler"]["mode"],
    factor=config["scheduler"]["factor"],
    patience=config["scheduler"]["patience"]
)

# ==================================================
# 7. TRAINING FUNCTION
# ==================================================

def train_one_epoch(model, loader):

    model.train()

    total_loss = 0.0
    total_samples = 0

    for images, labels, _ in loader:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=use_amp
        ):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()

        scaler.step(optimizer)
        scaler.update()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


# ==================================================
# 8. VALIDATION FUNCTION
# ==================================================

def evaluate(model, loader, return_predictions=False):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_labels = []
    all_predictions = []
    all_ids = []

    with torch.inference_mode():

        for images, labels, image_ids in loader:

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            labels_device = labels.to(
                DEVICE,
                non_blocking=True
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=use_amp
            ):
                outputs = model(images)
                loss = criterion(outputs, labels_device)

            predictions = outputs.argmax(dim=1)

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            all_labels.extend(labels.numpy().tolist())
            all_predictions.extend(
                predictions.cpu().numpy().tolist()
            )
            all_ids.extend(list(image_ids))

    qwk = cohen_kappa_score(
        all_labels,
        all_predictions,
        weights="quadratic"
    )

    if not np.isfinite(qwk):
        qwk = 0.0

    metrics = {
        "val_loss": total_loss / total_samples,
        "Accuracy": accuracy_score(
            all_labels, all_predictions
        ),
        "BalancedAccuracy": balanced_accuracy_score(
            all_labels, all_predictions
        ),
        "MacroF1": f1_score(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0
        ),
        "QWK": qwk
    }

    if return_predictions:
        return metrics, all_labels, all_predictions, all_ids

    return metrics


# ==================================================
# 9. TRAINING CONFIGURATION
# ==================================================

MAX_EPOCHS = config["training"]["max_epochs"]
EARLY_STOP_PATIENCE = config["early_stopping"]["patience"]

best_qwk = -float("inf")
epochs_without_improvement = 0

checkpoint_path = (
    CHECKPOINT_DIR / "resnet50_baseline_seed42_best.pth"
)

history = []

print("========================================")
print("RESNET-50 BASELINE TRAINING")
print("========================================")
print("Device:", DEVICE)
print("GPU:", torch.cuda.get_device_name(0))
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Batch size:", BATCH_SIZE)
print("Maximum epochs:", MAX_EPOCHS)
print("Mixed precision:", use_amp)


# ==================================================
# 10. MAIN TRAINING LOOP
# ==================================================

for epoch in range(1, MAX_EPOCHS + 1):

    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    train_loss = train_one_epoch(
        model,
        train_loader
    )

    val_metrics = evaluate(
        model,
        val_loader
    )

    current_qwk = val_metrics["QWK"]

    scheduler.step(current_qwk)

    current_backbone_lr = optimizer.param_groups[0]["lr"]
    current_classifier_lr = optimizer.param_groups[1]["lr"]

    record = {
        "epoch": epoch,
        "train_loss": train_loss,
        **val_metrics,
        "backbone_lr": current_backbone_lr,
        "classifier_lr": current_classifier_lr
    }

    history.append(record)

    # Save history after every epoch
    history_df = pd.DataFrame(history)

    history_path = (
        LOG_DIR / "resnet50_baseline_history.csv"
    )

    history_df.to_csv(
        history_path,
        index=False
    )

    # Save best checkpoint
    improved = current_qwk > best_qwk

    if improved:

        best_qwk = current_qwk
        epochs_without_improvement = 0

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_validation_qwk": best_qwk,
                "config": config
            },
            checkpoint_path
        )

    else:
        epochs_without_improvement += 1

    peak_memory = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    print(
        f"\nEpoch {epoch:02d}/{MAX_EPOCHS}"
        f" | Train Loss: {train_loss:.4f}"
        f" | Val Loss: {val_metrics['val_loss']:.4f}"
        f" | Val QWK: {current_qwk:.4f}"
        f" | Macro F1: {val_metrics['MacroF1']:.4f}"
        f" | Backbone LR: {current_backbone_lr:.2e}"
        f" | Peak GPU: {peak_memory:.2f} GB"
        f" | Best: {best_qwk:.4f}"
    )

    print(
        "Early stopping counter:",
        epochs_without_improvement,
        "/",
        EARLY_STOP_PATIENCE
    )

    if epochs_without_improvement >= EARLY_STOP_PATIENCE:

        print("\nEARLY STOPPING ACTIVATED")
        break


# ==================================================
# 11. RESTORE BEST CHECKPOINT
# ==================================================

checkpoint = torch.load(
    checkpoint_path,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

# ==================================================
# 12. FINAL VALIDATION REPORT
# ==================================================

final_metrics, y_true, y_pred, image_ids = evaluate(
    model,
    val_loader,
    return_predictions=True
)

print("\n========================================")
print("BEST MODEL VALIDATION RESULTS")
print("========================================")

print("Best epoch:", checkpoint["epoch"])

for name, value in final_metrics.items():
    print(f"{name}: {value:.4f}")

print("\nCLASSIFICATION REPORT")

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1, 2, 3, 4],
    target_names=[
        "No DR",
        "Mild",
        "Moderate",
        "Severe",
        "Proliferative DR"
    ],
    zero_division=0
)

print(report)

# Save classification report
with open(
    OUTPUT_DIR / "resnet50_validation_report.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(report)

# Save confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1, 2, 3, 4]
)

cm_df = pd.DataFrame(
    cm,
    index=[0, 1, 2, 3, 4],
    columns=[0, 1, 2, 3, 4]
)

cm_df.to_csv(
    OUTPUT_DIR / "resnet50_validation_confusion_matrix.csv"
)

print("\n========================================")
print("TRAINING COMPLETED")
print("Best checkpoint:", checkpoint_path)
print("Training history:", history_path)
print("========================================")
