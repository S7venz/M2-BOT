"""
Détection temps réel sur capture d'écran.
Appuie sur 'q' pour quitter.
"""
import time
from pathlib import Path
import cv2
import dxcam
import torch
from ultralytics import YOLO

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "runs" / "metin_v1" / "weights" / "best.pt"
CONF_THRESHOLD = 0.4
WINDOW_NAME = "M2-BOT detection"


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}. Lance train.py d'abord.")

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Device : {device}")

    model = YOLO(str(MODEL_PATH))
    camera = dxcam.create(output_color="BGR")
    camera.start(target_fps=60)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 720)

    last = time.time()
    fps = 0.0
    try:
        while True:
            frame = camera.get_latest_frame()
            if frame is None:
                continue

            results = model.predict(
                frame,
                conf=CONF_THRESHOLD,
                device=device,
                verbose=False,
            )
            annotated = results[0].plot()

            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
            last = now
            cv2.putText(
                annotated, f"FPS: {fps:.1f}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
            )

            cv2.imshow(WINDOW_NAME, annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
