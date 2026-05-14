"""
Entraînement YOLOv8 pour la détection de pierres de metin.

Avant de lancer :
  1) Place tes images annotées dans dataset/images/{train,val}
  2) Place les fichiers .txt YOLO correspondants dans dataset/labels/{train,val}
  3) pip install -r requirements.txt
"""
from pathlib import Path
from ultralytics import YOLO
import torch

ROOT = Path(__file__).parent
DATA_YAML = ROOT / "data.yaml"

BASE_MODEL = "yolov8n.pt"   # n=nano (rapide), s=small, m=medium, l=large
EPOCHS = 100
IMG_SIZE = 640
BATCH = 16
PROJECT_DIR = ROOT / "runs"
RUN_NAME = "metin_v1"


def count_dataset():
    img_train = list((ROOT / "dataset/train/images").glob("*"))
    img_val = list((ROOT / "dataset/valid/images").glob("*"))
    lbl_train = list((ROOT / "dataset/train/labels").glob("*.txt"))
    lbl_val = list((ROOT / "dataset/valid/labels").glob("*.txt"))
    print(f"  train: {len(img_train)} images / {len(lbl_train)} labels")
    print(f"  val  : {len(img_val)} images / {len(lbl_val)} labels")
    if not img_train or not img_val:
        raise RuntimeError("Dataset vide. Extrais d'abord le ZIP Roboflow dans dataset/.")


def main():
    print(f"CUDA disponible : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU : {torch.cuda.get_device_name(0)}")

    print("Dataset :")
    count_dataset()

    model = YOLO(BASE_MODEL)
    model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        project=str(PROJECT_DIR),
        name=RUN_NAME,
        patience=20,           # early stopping si pas d'amélioration
        save=True,
        plots=True,
        device=0 if torch.cuda.is_available() else "cpu",
    )

    best = PROJECT_DIR / RUN_NAME / "weights" / "best.pt"
    print(f"\nMeilleur modèle : {best}")
    print("Mets à jour detect.py avec ce chemin pour l'inférence temps réel.")


if __name__ == "__main__":
    main()
