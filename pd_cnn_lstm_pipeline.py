import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


# =========================================================
# 1. Memory-Safe Video Frame Sampling & Face Crop Preprocessing
# =========================================================
def _create_face_cascade() -> Optional[cv2.CascadeClassifier]:
    """
    Safely loads OpenCV's Haar Cascade face detector if exposed in the
    current OpenCV build; returns None to fall back to center-cropping.
    """
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        cascade_path = os.path.join(
            cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
        )
        cascade = cv2.CascadeClassifier(cascade_path)
        if not cascade.empty():
            return cascade
    return None


def load_sampled_frames(video_path: str, num_frames: int = 30) -> List[np.ndarray]:
    """
    Samples up to `num_frames` evenly across a video without buffering the
    entire video into RAM. Uses frame seeking when available and falls back
    to lightweight sequential sampling if needed.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sampled: List[np.ndarray] = []

    if total_frames > 1:
        target_indices = np.unique(
            np.linspace(0, total_frames - 1, num_frames, dtype=int)
        )
        seek_ok = True
        for idx in target_indices:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx)):
                seek_ok = False
                break
            ret, frame = cap.read()
            if not ret or frame is None:
                seek_ok = False
                break
            sampled.append(frame)

        if not seek_ok or len(sampled) == 0:
            cap.release()
            cap = cv2.VideoCapture(video_path)
            sampled = []
            target_set = set(int(i) for i in target_indices)
            max_idx = max(target_set) if target_set else 0
            cur = 0
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                if cur in target_set:
                    sampled.append(frame)
                cur += 1
                if cur > max_idx:
                    break
    else:
        ret, frame = cap.read()
        if ret and frame is not None:
            sampled.append(frame)

    cap.release()

    if len(sampled) == 0:
        raise ValueError(f"No readable frames found in video: {video_path}")

    while len(sampled) < num_frames:
        sampled.append(sampled[-1].copy())

    return sampled[:num_frames]


def crop_face_sequence(
    bgr_frames: List[np.ndarray],
    img_size: int = 160,
    face_cascade: Optional[cv2.CascadeClassifier] = None,
    return_stats: bool = False,
) -> np.ndarray | Tuple[np.ndarray, Dict[str, int]]:
    """
    Detects and crops the primary face in each frame when CascadeClassifier is
    available (with previous-box memory and center-crop fallback), returning a
    float32 array of shape (T, 3, H, W) in range [0.0, 1.0].
    """
    if face_cascade is None:
        face_cascade = _create_face_cascade()

    last_box: Optional[Tuple[int, int, int, int]] = None
    sequence: List[np.ndarray] = []
    detected_count = 0
    fallback_count = 0

    for bgr in bgr_frames:
        h, w, _ = bgr.shape
        faces = ()

        if face_cascade is not None and not face_cascade.empty():
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.15,
                minNeighbors=5,
                minSize=(60, 60),
            )

        if len(faces) > 0:
            detected_count += 1
            x, y, fw, fh = max(faces, key=lambda box: box[2] * box[3])
            pad_x = int(0.15 * fw)
            pad_y = int(0.20 * fh)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(w, x + fw + pad_x)
            y2 = min(h, y + fh + pad_y)
            last_box = (x1, y1, x2, y2)
        elif last_box is not None:
            fallback_count += 1
            x1, y1, x2, y2 = last_box
        else:
            fallback_count += 1
            side = min(h, w)
            x1 = (w - side) // 2
            y1 = (h - side) // 2
            x2 = x1 + side
            y2 = y1 + side

        crop = bgr[y1:y2, x1:x2]
        if crop.size == 0:
            crop = bgr

        resized = cv2.resize(crop, (img_size, img_size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        chw = np.transpose(rgb, (2, 0, 1))
        sequence.append(chw)

    stacked = np.stack(sequence, axis=0)  # (T, 3, H, W)
    if return_stats:
        return stacked, {
            "frames_face_detected": detected_count,
            "frames_fallback_crop": fallback_count,
        }
    return stacked


# =========================================================
# 2. PyTorch Dataset for Facial Video Clips
# =========================================================
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


class PDVideoDataset(Dataset):
    """
    Loads labeled videos from:
      root_dir/healthy/*.mp4      -> label 0
      root_dir/parkinsons/*.mp4   -> label 1
    """

    def __init__(
        self,
        root_dir: str,
        num_frames: int = 30,
        img_size: int = 160,
        is_train: bool = True,
    ):
        self.root_dir = Path(root_dir)
        self.num_frames = num_frames
        self.img_size = img_size
        self.is_train = is_train

        class_map = {"healthy": 0, "parkinsons": 1}
        self.samples: List[Tuple[str, int]] = []

        for class_name, label in class_map.items():
            class_folder = self.root_dir / class_name
            if not class_folder.exists():
                continue
            for file_path in sorted(class_folder.iterdir()):
                if file_path.is_file() and file_path.suffix.lower() in VIDEO_EXTENSIONS:
                    self.samples.append((str(file_path), label))

        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
        self.face_cascade = _create_face_cascade()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        video_path, label = self.samples[idx]
        raw_frames = load_sampled_frames(video_path, num_frames=self.num_frames)

        if self.is_train and np.random.rand() < 0.5:
            raw_frames = [cv2.flip(f, 1) for f in raw_frames]

        seq = crop_face_sequence(
            raw_frames,
            img_size=self.img_size,
            face_cascade=self.face_cascade,
        )
        tensor_seq = torch.tensor(seq, dtype=torch.float32)

        for t in range(tensor_seq.shape[0]):
            tensor_seq[t] = self.normalize(tensor_seq[t])

        return tensor_seq, torch.tensor(label, dtype=torch.long)


# =========================================================
# 3. CNN + Bidirectional LSTM Architecture
# =========================================================
class CNNLSTMClassifier(nn.Module):
    """
    Spatial CNN (ResNet18) + Temporal Bidirectional LSTM for video-level
    whole-face screening (Healthy vs. Parkinson's Disease Indicators).
    """

    def __init__(
        self,
        lstm_hidden_size: int = 128,
        lstm_layers: int = 1,
        num_classes: int = 2,
        dropout: float = 0.35,
        pretrained: bool = True,
        freeze_cnn_early_blocks: bool = True,
    ):
        super().__init__()

        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)
        feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.cnn = backbone

        if freeze_cnn_early_blocks and pretrained:
            for name, param in self.cnn.named_parameters():
                if not name.startswith(("layer3", "layer4")):
                    param.requires_grad = False

        self.lstm = nn.LSTM(
            input_size=feat_dim,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        lstm_out_dim = lstm_hidden_size * 2
        self.head = nn.Sequential(
            nn.LayerNorm(lstm_out_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(lstm_out_dim * 2, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x.shape
        flat_frames = x.view(b * t, c, h, w)
        spatial_feats = self.cnn(flat_frames)
        seq_feats = spatial_feats.view(b, t, -1)

        lstm_out, _ = self.lstm(seq_feats)
        mean_pool = torch.mean(lstm_out, dim=1)
        max_pool, _ = torch.max(lstm_out, dim=1)
        temporal_repr = torch.cat([mean_pool, max_pool], dim=1)

        return self.head(temporal_repr)


# =========================================================
# 4. Training & Validation Functions
# =========================================================
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, List[int], List[int]]:
    model.eval()
    total_loss = 0.0
    all_preds: List[int] = []
    all_targets: List[int] = []

    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(x_batch)
            loss = criterion(logits, y_batch)

            total_loss += loss.item() * y_batch.size(0)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(y_batch.cpu().tolist())

    avg_loss = total_loss / max(1, len(all_targets))
    acc = accuracy_score(all_targets, all_preds) if all_targets else 0.0
    return avg_loss, acc, all_targets, all_preds


def _load_checkpoint_state(weights_path: str, device: torch.device) -> Dict[str, torch.Tensor]:
    try:
        loaded = torch.load(weights_path, map_location=device, weights_only=True)
    except TypeError:
        loaded = torch.load(weights_path, map_location=device)
    if isinstance(loaded, dict) and "state_dict" in loaded and isinstance(loaded["state_dict"], dict):
        return loaded["state_dict"]
    if isinstance(loaded, dict) and "model_state_dict" in loaded and isinstance(loaded["model_state_dict"], dict):
        return loaded["model_state_dict"]
    return loaded


def train_pipeline(
    data_dir: str,
    save_path: str = "pd_cnn_lstm_best.pt",
    epochs: int = 15,
    batch_size: int = 4,
    lr: float = 1e-4,
    num_frames: int = 30,
    img_size: int = 160,
    pretrained: bool = True,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    train_dataset = PDVideoDataset(
        os.path.join(data_dir, "train"),
        num_frames=num_frames,
        img_size=img_size,
        is_train=True,
    )
    val_dataset = PDVideoDataset(
        os.path.join(data_dir, "val"),
        num_frames=num_frames,
        img_size=img_size,
        is_train=False,
    )

    if len(train_dataset) == 0:
        raise RuntimeError(
            f"No training videos found under '{os.path.join(data_dir, 'train')}'. "
            "Place videos inside train/healthy and train/parkinsons."
        )

    # Class-weighted loss helps prevent majority-class collapse on small datasets
    counts = np.bincount([label for _, label in train_dataset.samples], minlength=2)
    total = max(1, counts.sum())
    class_weights = torch.tensor(
        [total / (2.0 * max(1, counts[0])), total / (2.0 * max(1, counts[1]))],
        dtype=torch.float32,
        device=device,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False
    )
    val_loader = (
        DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False
        )
        if len(val_dataset) > 0
        else None
    )

    model = CNNLSTMClassifier(
        lstm_hidden_size=128,
        lstm_layers=1,
        num_classes=2,
        dropout=0.35,
        pretrained=pretrained,
        freeze_cnn_early_blocks=True,
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_val_acc = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_preds: List[int] = []
        train_targets: List[int] = []

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            train_loss += loss.item() * y_batch.size(0)
            preds = torch.argmax(logits, dim=1)
            train_preds.extend(preds.cpu().tolist())
            train_targets.extend(y_batch.cpu().tolist())

        scheduler.step()
        avg_train_loss = train_loss / len(train_targets)
        train_acc = accuracy_score(train_targets, train_preds)

        if val_loader is not None:
            val_loss, val_acc, _, _ = evaluate_model(model, val_loader, criterion, device)
            print(
                f"Epoch [{epoch:02d}/{epochs:02d}] | "
                f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc*100:.2f}% | "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc*100:.2f}%"
            )
            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), save_path)
        else:
            print(
                f"Epoch [{epoch:02d}/{epochs:02d}] | "
                f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc*100:.2f}%"
            )
            torch.save(model.state_dict(), save_path)

    print(f"Saved model weights to: {save_path}")

    if val_loader is not None and len(val_dataset) > 0:
        state_dict = _load_checkpoint_state(save_path, device)
        model.load_state_dict(state_dict)
        _, _, val_y, val_pred = evaluate_model(model, val_loader, criterion, device)
        print("\nValidation Confusion Matrix [rows=true, cols=pred]:")
        print(confusion_matrix(val_y, val_pred))
        print("\nClassification Report:")
        print(
            classification_report(
                val_y,
                val_pred,
                target_names=["Healthy", "Parkinson's Indicators"],
                zero_division=0,
            )
        )


# =========================================================
# 5. Single Video Prediction Function
# =========================================================
def predict_video(
    video_path: str,
    weights_path: Optional[str] = None,
    num_frames: int = 30,
    img_size: int = 160,
    pretrained: bool = False,
    pd_threshold: float = 0.50,
    use_tta: bool = True,
    invert_labels: bool = False,
) -> Dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CNNLSTMClassifier(
        lstm_hidden_size=128,
        lstm_layers=1,
        num_classes=2,
        dropout=0.35,
        pretrained=pretrained,
        freeze_cnn_early_blocks=False,
    ).to(device)

    weights_loaded = False
    if weights_path and os.path.exists(weights_path):
        state_dict = _load_checkpoint_state(weights_path, device)
        model.load_state_dict(state_dict, strict=True)
        weights_loaded = True
    else:
        raise FileNotFoundError(
            f"Trained weights not found at '{weights_path}'. Train or supply a valid .pt checkpoint."
        )

    model.eval()

    face_cascade = _create_face_cascade()
    raw_frames = load_sampled_frames(video_path, num_frames=num_frames)
    seq, crop_stats = crop_face_sequence(
        raw_frames,
        img_size=img_size,
        face_cascade=face_cascade,
        return_stats=True,
    )

    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )

    def _to_tensor(arr: np.ndarray) -> torch.Tensor:
        t_seq = torch.tensor(arr, dtype=torch.float32)
        for t in range(t_seq.shape[0]):
            t_seq[t] = normalize(t_seq[t])
        return t_seq.unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(_to_tensor(seq))
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        if use_tta:
            flipped_seq = seq[:, :, :, ::-1].copy()
            flip_logits = model(_to_tensor(flipped_seq))
            flip_probs = torch.softmax(flip_logits, dim=1).squeeze(0).cpu().numpy()
            probs = 0.5 * (probs + flip_probs)

    if invert_labels:
        probs = probs[::-1]

    healthy_prob = float(probs[0])
    pd_prob = float(probs[1])
    is_pd = pd_prob >= pd_threshold

    return {
        "video": video_path,
        "weights_loaded": weights_loaded,
        "classification": (
            "Parkinson's Disease Indicators Detected"
            if is_pd
            else "Healthy Movement Pattern"
        ),
        "healthy_probability": round(healthy_prob, 4),
        "pd_probability": round(pd_prob, 4),
        "face_crop_stats": crop_stats,
        "note": (
            "Whole-face CNN+BiLSTM screening prototype; verify accuracy on a "
            "held-out validation set and consult a clinician for diagnosis."
        ),
    }


# =========================================================
# 6. CLI Entry Point
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CNN + LSTM Parkinson's Facial Video Classifier")
    parser.add_argument("--mode", choices=["train", "predict", "smoke"], default="smoke")
    parser.add_argument("--data_dir", type=str, default="dataset")
    parser.add_argument("--video", type=str, default="")
    parser.add_argument("--weights", type=str, default="pd_cnn_lstm_best.pt")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_frames", type=int, default=30)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--no_tta", action="store_true")
    parser.add_argument("--invert_labels", action="store_true")
    args = parser.parse_args()

    if args.mode == "smoke":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = CNNLSTMClassifier(pretrained=False).to(dev)
        dummy_x = torch.randn(2, args.num_frames, 3, 160, 160, device=dev)
        dummy_y = torch.tensor([0, 1], dtype=torch.long, device=dev)
        out = net(dummy_x)
        loss = nn.CrossEntropyLoss()(out, dummy_y)
        loss.backward()
        print("Smoke test passed! Logits shape:", tuple(out.shape), "Loss:", round(loss.item(), 4))
    elif args.mode == "train":
        train_pipeline(
            data_dir=args.data_dir,
            save_path=args.weights,
            epochs=args.epochs,
            batch_size=args.batch_size,
            num_frames=args.num_frames,
            pretrained=True,
        )
    elif args.mode == "predict":
        if not args.video:
            raise ValueError("Please pass --video path/to/video.mp4 in predict mode.")
        res = predict_video(
            video_path=args.video,
            weights_path=args.weights,
            num_frames=args.num_frames,
            pd_threshold=args.threshold,
            use_tta=not args.no_tta,
            invert_labels=args.invert_labels,
        )
        for k, v in res.items():
            print(f"{k}: {v}")