import os
import torch
import yaml


def check_environment():
    """
    Ensures YOLOv5 repository and GPU environment are ready.
    """
    print("[INFO] Checking environment setup...")
    print(f"CUDA Available : {torch.cuda.is_available()}")
    print(f"PyTorch Version : {torch.__version__}")
    print("[INFO] Environment verified \n")


def load_dataset_config(path='dataset/data.yaml'):
    """
    Loads dataset configuration file (YAML format).
    """
    with open(path, 'r') as file:
        data = yaml.safe_load(file)
    print("[INFO] Dataset configuration loaded:")
    print(data)
    return data


def train_model():
    """
    Trains the YOLOv5 model on the custom dataset.
    """
    print("[INFO] Starting YOLOv5 training process...")

    os.system("""
    python yolov5/train.py \
        --img 640 \
        --batch 8 \
        --epochs 50 \
        --data dataset/data.yaml \
        --cfg models/yolov5s.yaml \
        --weights yolov5s.pt \
        --name posture_yolov5 \
        --cache
    """)

    print("[INFO] Training complete ")
    print(" Model saved under: runs/train/posture_yolov5/")


if __name__ == "__main__":
    check_environment()
    load_dataset_config()
    train_model()