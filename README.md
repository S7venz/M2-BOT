# M2-BOT

Metin2 bot using machine learning to detect stones.

Real-time metin stone detection for Metin2 using YOLOv8. Personal learning
project on object detection, computer vision, and live screen inference —
follow-up to a 2024 university project on image classification (CNN +
transfer learning in Keras).

> Educational use only, on a personal private server.

## Stack

- **Ultralytics YOLOv8** (PyTorch) — object detection model
- **Roboflow** — dataset annotation
- **dxcam** — fast Windows screen capture
- **OpenCV** — detection overlay
- **Google Colab** — training (free T4 GPU)

## Project structure

```
M2-BOT/
├── data.yaml          YOLO dataset configuration
├── train.py           Training entry point
├── detect.py          Real-time screen-capture inference
├── requirements.txt
└── dataset/           (gitignored — host on Drive)
    ├── images/{train,val}
    └── labels/{train,val}
```

## Workflow

### 1. Annotate

Upload screenshots to [Roboflow](https://roboflow.com/), draw bounding boxes
around metin stones (class `metin`), export in **YOLOv8** format. Place the
files into `dataset/images/{train,val}` and `dataset/labels/{train,val}`.

### 2. Train (Google Colab recommended)

```python
!git clone https://github.com/S7venz/M2-BOT.git
%cd M2-BOT
!pip install -r requirements.txt

from google.colab import drive
drive.mount('/content/drive')
!unzip /content/drive/MyDrive/metin_dataset.zip -d dataset/

!python train.py
```

Local training also works (CPU fallback is automatic) but is slow without
an NVIDIA GPU.

### 3. Detect

Download `best.pt` from the Colab run into `runs/metin_v1/weights/`, then:

```bash
python detect.py
```

Press `q` to quit.

## Notes on AMD GPU (Windows)

PyTorch CUDA is NVIDIA-only. On AMD + Windows:

- **Training** — use Google Colab (free T4 NVIDIA GPU).
- **Inference** — CPU works for static targets. For acceleration, export
  the model to ONNX and run with `onnxruntime-directml`.
