import argparse
import hashlib
import json
import os
import shutil
import time
import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from skimage.feature import hog
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, Dataset

CATEGORIES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_and_split_dataset(raw_dir: str, out_dir: str = "dataset", seed: int = 42) -> pd.DataFrame:
    records = []
    corrupted = 0
    for label in sorted(CATEGORIES):
        cat_dir = os.path.join(raw_dir, label)
        if not os.path.isdir(cat_dir):
            continue
        for fname in sorted(os.listdir(cat_dir)):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in IMAGE_EXTS:
                continue
            src_path = os.path.join(cat_dir, fname)
            img = cv2.imread(src_path)
            if img is None or img.size == 0:
                corrupted += 1
                continue
            h, w, _ = img.shape
            records.append({
                "src_path": src_path,
                "filename": fname,
                "label": label,
                "width": int(w),
                "height": int(h),
                "format": ext.lstrip(".").upper().replace("JPG", "JPEG"),
                "sha256": sha256_file(src_path),
            })

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError("No valid images found in raw directory.")

    dup_hashes = df.groupby("sha256")["label"].nunique()
    conflicting_hashes = set(dup_hashes[dup_hashes > 1].index)
    df = df[~df["sha256"].isin(conflicting_hashes)].copy()
    df = df.drop_duplicates(subset=["sha256"], keep="first").reset_index(drop=True)

    train_df, temp_df = train_test_split(df, test_size=0.20, stratify=df["label"], random_state=seed)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["label"], random_state=seed)

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    train_df["split"] = "train"
    val_df["split"] = "validation"
    test_df["split"] = "test"

    final_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    rel_paths = []
    for _, row in final_df.iterrows():
        rel = os.path.join("images", row["split"], row["label"], row["filename"])
        dst = os.path.join(out_dir, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(row["src_path"], dst)
        rel_paths.append(rel.replace("\\", "/"))

    final_df["image_path"] = rel_paths
    out_meta = final_df[["image_path", "label", "split", "width", "height", "format", "sha256"]]
    os.makedirs(out_dir, exist_ok=True)
    out_meta.to_csv(os.path.join(out_dir, "metadata.csv"), index=False)
    print(f"Corrupted skipped: {corrupted} | Conflicting duplicates removed: {len(conflicting_hashes)}")
    print(f"Total cleaned images: {len(out_meta)} | Split: {out_meta['split'].value_counts().to_dict()}")
    return out_meta


def extract_feature(image_path: str) -> np.ndarray:
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (48, 48), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    h = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    hist = []
    for channel in range(3):
        values, _ = np.histogram(img[:, :, channel], bins=16, range=(0, 256), density=True)
        hist.extend(values.astype(np.float32))
    return np.concatenate([h.astype(np.float32), np.asarray(hist, dtype=np.float32)])


def train_and_evaluate_classical(data_dir: str = "dataset", model_dir: str = "models", report_dir: str = "reports"):
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)
    metadata = pd.read_csv(os.path.join(data_dir, "metadata.csv"))
    classes = sorted(metadata["label"].unique())

    X = np.vstack([extract_feature(os.path.join(data_dir, p)) for p in metadata["image_path"]])
    y = metadata["label"].to_numpy()
    split = metadata["split"].to_numpy()

    X_train, y_train = X[split == "train"], y[split == "train"]
    X_val, y_val = X[split == "validation"], y[split == "validation"]
    X_test, y_test = X[split == "test"], y[split == "test"]
    test_paths = metadata.loc[split == "test", "image_path"].to_numpy()

    models = {
        "svm_rbf__hog_colour": make_pipeline(
            StandardScaler(), SVC(C=5, kernel="rbf", gamma="scale", class_weight="balanced", probability=True)
        ),
        "random_forest_hog_colour": RandomForestClassifier(
            n_estimators=250, random_state=42, class_weight="balanced", n_jobs=-1
        ),
        "knn_hog_colour": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1)
        ),
    }

    summary = {}
    rows = []
    for name, model in models.items():
        start = time.time()
        model.fit(X_train, y_train)
        elapsed = round(time.time() - start, 2)

        val_pred = model.predict(X_val)
        test_pred = model.predict(X_test)
        report = classification_report(y_test, test_pred, labels=classes, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_test, test_pred, labels=classes)

        joblib.dump(model, os.path.join(model_dir, f"{name}.joblib"))
        pd.DataFrame(cm, index=classes, columns=classes).to_csv(os.path.join(report_dir, f"{name}_confusion_matrix.csv"))
        pd.DataFrame({"image_path": test_paths, "actual": y_test, "predicted": test_pred}).to_csv(
            os.path.join(report_dir, f"{name}_test_predictions.csv"), index=False
        )

        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm, interpolation="nearest")
        ax.set_title(f"{name} Confusion Matrix")
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_xticks(range(len(classes)), classes, rotation=35, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(os.path.join(report_dir, f"{name}_confusion_matrix.png"), dpi=160)
        plt.close(fig)

        val_acc = round(accuracy_score(y_val, val_pred) * 100, 2)
        test_acc = round(accuracy_score(y_test, test_pred) * 100, 2)
        summary[name] = {
            "validation_accuracy_percent": val_acc,
            "test_accuracy_percent": test_acc,
            "macro_f1_percent": round(report["macro avg"]["f1-score"] * 100, 2),
            "weighted_f1_percent": round(report["weighted avg"]["f1-score"] * 100, 2),
            "training_seconds": elapsed,
            "per_class": report,
            "confusion_matrix": cm.tolist(),
        }
        rows.append({
            "Model": name,
            "Validation Accuracy (%)": val_acc,
            "Test Accuracy (%)": test_acc,
            "Macro F1 (%)": summary[name]["macro_f1_percent"],
            "Weighted F1 (%)": summary[name]["weighted_f1_percent"],
        })

    with open(os.path.join(report_dir, "evaluation_metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    pd.DataFrame(rows).to_csv(os.path.join(report_dir, "model_metrics_summary.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))


class WasteImageDataset(Dataset):
    def __init__(self, df: pd.DataFrame, data_dir: str, class_to_idx: dict, img_size: int = 128):
        self.df = df.reset_index(drop=True)
        self.data_dir = data_dir
        self.class_to_idx = class_to_idx
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        full_path = os.path.join(self.data_dir, row["image_path"])
        img = cv2.imread(full_path)
        if img is None:
            raise FileNotFoundError(f"Image not found: {full_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        return tensor, self.class_to_idx[row["label"]]


class CompactCNN(nn.Module):
    def __init__(self, num_classes: int = 6):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def evaluate_cnn(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            total_loss += loss.item() * y.size(0)
            correct += (out.argmax(dim=1) == y).sum().item()
            total += y.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def train_cnn(data_dir: str = "dataset", model_dir: str = "models", report_dir: str = "reports", epochs: int = 15, batch_size: int = 32, lr: float = 1e-3):
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)
    meta = pd.read_csv(os.path.join(data_dir, "metadata.csv"))
    classes = sorted(meta["label"].unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}

    train_loader = DataLoader(WasteImageDataset(meta[meta["split"] == "train"], data_dir, class_to_idx), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(WasteImageDataset(meta[meta["split"] == "validation"], data_dir, class_to_idx), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(WasteImageDataset(meta[meta["split"] == "test"], data_dir, class_to_idx), batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CompactCNN(num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = []
    start_t = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * y.size(0)
            tr_correct += (out.argmax(dim=1) == y).sum().item()
            tr_total += y.size(0)

        val_loss, val_acc = evaluate_cnn(model, val_loader, criterion, device)
        history.append({
            "epoch": epoch,
            "train_loss": round(tr_loss / max(tr_total, 1), 6),
            "train_accuracy": round(tr_correct / max(tr_total, 1), 6),
            "validation_loss": round(val_loss, 6),
            "validation_accuracy": round(val_acc, 6),
        })
        print(f"Epoch {epoch}/{epochs} - Val Accuracy: {val_acc * 100:.2f}%")

    test_loss, test_acc = evaluate_cnn(model, test_loader, criterion, device)
    torch.save(model.state_dict(), os.path.join(model_dir, "compact_cnn_garbage.pth"))
    pd.DataFrame(history).to_csv(os.path.join(report_dir, "compact_cnn_history.csv"), index=False)
    with open(os.path.join(report_dir, "cnn_training_metrics.json"), "w") as f:
        json.dump({
            "framework": "PyTorch",
            "device": str(device),
            "epochs_completed": epochs,
            "training_seconds": round(time.time() - start_t, 2),
            "test_loss": round(test_loss, 6),
            "test_accuracy": round(test_acc, 6),
            "history": history,
            "class_to_idx": class_to_idx,
        }, f, indent=2)
    print(f"CompactCNN Test Accuracy: {test_acc * 100:.2f}%")


def predict_single_image(image_path: str, model_path: str = "models/svm_rbf__hog_colour.joblib"):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    model = joblib.load(model_path)
    features = extract_feature(image_path).reshape(1, -1)
    pred = model.predict(features)[0]
    print("Predicted waste category:", pred)
    if hasattr(model, "predict_proba"):
        try:
            probs = model.predict_proba(features)[0]
            print("Confidence:", f"{float(np.max(probs)) * 100:.2f}%")
        except AttributeError:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smart Waste Classification Pipeline")
    parser.add_argument("--mode", choices=["clean", "train_ml", "train_cnn", "predict"], default="train_ml")
    parser.add_argument("--raw-dir", default="raw_dataset", help="Raw images directory for clean mode")
    parser.add_argument("--data-dir", default="dataset", help="Cleaned dataset directory")
    parser.add_argument("--image", default="", help="Image path for single prediction")
    parser.add_argument("--epochs", type=int, default=15, help="Epochs for CNN training")
    args = parser.parse_args()

    if args.mode == "clean":
        clean_and_split_dataset(args.raw_dir, args.data_dir)
    elif args.mode == "train_ml":
        train_and_evaluate_classical(args.data_dir)
    elif args.mode == "train_cnn":
        train_cnn(args.data_dir, epochs=args.epochs)
    elif args.mode == "predict":
        if not args.image:
            raise ValueError("Provide --image path for prediction mode.")
        predict_single_image(args.image)
