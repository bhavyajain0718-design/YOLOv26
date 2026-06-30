# YOLO26 Object Detection — Operating Room Equipment

A YOLOv26 (Ultralytics) model trained to detect operating room equipment from images: C-ARM, Chairs, Medical Display, Monitor, and O-ARM.

## Project Structure

```
yolo26/
├── myenv/                  # Python virtual environment (not tracked)
├── train/                  # Training images + labels
├── valid/                  # Validation images + labels
├── test/                   # Test images + labels
├── data.yaml                # Dataset config (classes, paths)
├── yolo26n.pt                # Pretrained YOLO26-nano weights
├── yolo26_train.py           # Training script
└── README.roboflow.txt       # Dataset metadata from Roboflow
```

## Classes

| Class | Images | Instances | mAP50 |
|---|---|---|---|
| C-ARM | 17 | 21 | 0.726 |
| Chairs | 6 | 11 | 0.884 |
| Medical_Display | 13 | 20 | 0.664 |
| Monitor | 26 | 73 | 0.422 |
| O-ARM | 20 | 23 | 0.801 |
| **All** | **43** | **148** | **0.699** |

## Requirements

- A Linux machine (WSL Ubuntu works fine)
- Python 3.12
- ~1–2 GB free disk space for the dataset and weights

## Setup on a New Machine

### 1. Check Python and create a virtual environment

```bash
python3 --version
sudo apt update
sudo apt install python3.12-venv
python3 -m venv myenv
source myenv/bin/activate
```

### 2. Install dependencies

```bash
pip install ultralytics
```

### 3. Download the dataset

This pulls the labeled dataset (train/valid/test splits + `data.yaml`) from Roboflow and unpacks it into the project folder:

```bash
curl -L "https://app.roboflow.com/ds/d9syoovWsf?key=AjPWkxBr19" > roboflow.zip; unzip roboflow.zip; rm roboflow.zip
```

> Run this from inside the `yolo26/` project directory so the extracted `train/`, `valid/`, `test/`, and `data.yaml` land in the right place.

### 4. Update the data path

Open `data.yaml` (and `yolo26_train.py` if needed) and make sure the path to `data.yaml` in the training script matches your machine's actual path, e.g.:

```python
results = model.train(data="/home/<your-username>/yolo26/data.yaml", epochs=300, imgsz=640)
```

## Training

With the virtual environment activated:

```bash
python3 yolo26_train.py
```

This loads the pretrained `yolo26n.pt` weights and fine-tunes on the custom dataset for 300 epochs. Results (weights, metrics, plots) are saved automatically to a new folder under `runs/detect/train-<n>/`.

## Notes

- The script currently loads weights via `from ultralytics import YOLO` — make sure `ultralytics` is installed in the active virtual environment before running.
- Monitor class has the lowest mAP50 (0.422) and likely needs more training images or harder negative examples to improve.
- Re-running `yolo26_train.py` creates a new `train-N` folder each time, so previous runs aren't overwritten.
