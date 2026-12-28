import argparse
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch
from torch.utils.data import DataLoader

# Import your actual classes from pd_cnn_lstm_pipeline.py
from pd_cnn_lstm_pipeline import CNNLSTMClassifier, PDVideoDataset


def main():
  parser = argparse.ArgumentParser(
      description="Compute confusion matrix and metrics for CNNLSTMClassifier"
  )
  parser.add_argument(
      "--data_dir",
      type=str,
      default="dataset/val",
      help="Folder containing healthy/ and parkinsons/ subfolders (e.g., dataset/val or dataset/test)",
  )
  parser.add_argument(
      "--weights", type=str, default="pd_cnn_lstm_best.pt", help="Path to .pt weights"
  )
  parser.add_argument("--batch_size", type=int, default=4)
  parser.add_argument("--num_frames", type=int, default=30)
  parser.add_argument("--img_size", type=int, default=160)
  args = parser.parse_args()

  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  print(f"Evaluating on device: {device}")

  dataset = PDVideoDataset(
      root_dir=args.data_dir,
      num_frames=args.num_frames,
      img_size=args.img_size,
      is_train=False,
  )
  if len(dataset) == 0:
    raise RuntimeError(
        f"No videos found in '{args.data_dir}'. Expected subfolders 'healthy/' and"
        " 'parkinsons/'."
    )

  loader = DataLoader(
      dataset,
      batch_size=args.batch_size,
      shuffle=False,
      num_workers=0,
      pin_memory=False,
  )

  # Match the architecture arguments used during training
  model = CNNLSTMClassifier(
      lstm_hidden_size=128,
      lstm_layers=1,
      num_classes=2,
      dropout=0.35,
      pretrained=False,
      freeze_cnn_early_blocks=False,
  ).to(device)

  weights_path = Path(args.weights)
  if not weights_path.exists():
    raise FileNotFoundError(f"Weights file not found: {weights_path}")

  checkpoint = torch.load(weights_path, map_location=device)
  if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
  else:
    model.load_state_dict(checkpoint)

  y_true = []
  y_pred = []

  model.eval()
  with torch.no_grad():
    for clips, labels in loader:
      clips = clips.to(device)
      logits = model(clips)
      preds = torch.argmax(logits, dim=1).cpu().numpy()

      y_true.extend(labels.cpu().numpy())
      y_pred.extend(preds)

  # In PDVideoDataset: 0 = healthy, 1 = parkinsons (positive class)
  tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

  acc = accuracy_score(y_true, y_pred) * 100
  bal_acc = balanced_accuracy_score(y_true, y_pred) * 100
  prec = precision_score(y_true, y_pred, zero_division=0) * 100
  rec = recall_score(y_true, y_pred, zero_division=0) * 100
  f1 = f1_score(y_true, y_pred, zero_division=0) * 100

  print("\n--- Confusion Matrix Counts (0=Healthy, 1=Parkinson's) ---")
  print(f"TP = {tp} | FP = {fp}")
  print(f"FN = {fn} | TN = {tn}")

  print("\n--- Evaluation Metrics ---")
  print(f"Accuracy          : {acc:.2f}%")
  print(f"Balanced Accuracy : {bal_acc:.2f}%")
  print(f"Precision         : {prec:.2f}%")
  print(f"Recall            : {rec:.2f}%")
  print(f"F1-Score          : {f1:.2f}%")

  print("\n--- Classification Report ---")
  print(
      classification_report(
          y_true,
          y_pred,
          target_names=["Healthy (0)", "Parkinson's (1)"],
          zero_division=0,
      )
  )


if __name__ == "__main__":
  main()